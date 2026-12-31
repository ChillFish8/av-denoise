use crate::gpu::GpuClient;
use crate::nl4d::wiener::WienerPreset;
use crate::nl4d::wiener::kernels::{BLOCK_PIXELS, WienerBindings, WienerGeometry, launch_wiener};

const BLOCK: u32 = 8;
const STEP: u32 = 4;
const HALF_MARGIN: i32 = 2;
const FRAC_FAST_PATH: f32 = 0.05;
const CONF_HARD_OCCLUSION: f32 = -0.99;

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

pub(super) const SPATIAL_SCALE_8: [f32; 8] = [
    2.828_427,
    2.343_334_2,
    1.932_871,
    1.597_037_4,
    1.335_833_6,
    1.149_259_4,
    1.037_314_8,
    1.000_000_0,
];

#[rustfmt::skip]
pub(super) const DCT8_BASIS: [f32; 64] = [
    0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338, 0.35355338,
    0.49039263, 0.4157348, 0.27778512, 0.09754516, -0.09754516, -0.27778512, -0.4157348, -0.49039263,
    0.46193975, 0.19134171, -0.19134171, -0.46193975, -0.46193975, -0.19134171, 0.19134171, 0.46193975,
    0.4157348, -0.09754516, -0.49039263, -0.27778512, 0.27778512, 0.49039263, 0.09754516, -0.4157348,
    0.35355338, -0.35355338, -0.35355338, 0.35355338, 0.35355338, -0.35355338, -0.35355338, 0.35355338,
    0.27778512, -0.49039263, 0.09754516, 0.4157348, -0.4157348, -0.09754516, 0.49039263, -0.27778512,
    0.19134171, -0.46193975, 0.46193975, -0.19134171, -0.19134171, 0.46193975, -0.46193975, 0.19134171,
    0.09754516, -0.27778512, 0.4157348, -0.49039263, 0.49039263, -0.4157348, 0.27778512, -0.09754516,
];

/// GPU outputs from running Pass 1 (`filter`) followed by Pass 2 (`overlap`).
#[derive(Debug, Clone)]
pub(super) struct GpuWienerOutput {
    pub filtered_blocks: Vec<f32>,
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

fn catmull_rom_weights(frac: f32) -> (f32, f32, f32, f32) {
    let frac_sq = frac * frac;
    let frac_cu = frac_sq * frac;
    let w0 = -0.5 * frac_cu + frac_sq - 0.5 * frac;
    let w1 = 1.5 * frac_cu - 2.5 * frac_sq + 1.0;
    let w2 = -1.5 * frac_cu + 2.0 * frac_sq + 0.5 * frac;
    let w3 = 0.5 * frac_cu - 0.5 * frac_sq;
    (w0, w1, w2, w3)
}

fn is_center_in_bounds(center_x: f32, center_y: f32, vx: f32, vy: f32, width: u32, height: u32) -> bool {
    let wx = center_x + vx;
    let wy = center_y + vy;
    (wx >= -0.5) && (wx <= (width - 1) as f32 + 0.5) && (wy >= -0.5) && (wy <= (height - 1) as f32 + 0.5)
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors shader sample_catmull_rom_plane arguments"
)]
fn sample_catmull_rom_plane(
    plane: &[f32],
    plane_base: usize,
    width: u32,
    height: u32,
    channels: u32,
    lane: u32,
    coord_x: f32,
    coord_y: f32,
) -> f32 {
    let max_x = width as i32 - 1;
    let max_y = height as i32 - 1;
    let w_usize = width as usize;
    let ch_usize = channels as usize;
    let lane_usize = lane as usize;

    let rx = coord_x.round();
    let ry = coord_y.round();

    if (coord_x - rx).abs() < FRAC_FAST_PATH && (coord_y - ry).abs() < FRAC_FAST_PATH {
        let fast_x = (rx as i32).clamp(0, max_x) as usize;
        let fast_y = (ry as i32).clamp(0, max_y) as usize;
        return plane[plane_base + (fast_y * w_usize + fast_x) * ch_usize + lane_usize];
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
    for (row_idx, &row_y) in ys.iter().enumerate() {
        let base_y = plane_base + row_y * w_usize * ch_usize;
        let p0 = plane[base_y + xs[0] * ch_usize + lane_usize];
        let p1 = plane[base_y + xs[1] * ch_usize + lane_usize];
        let p2 = plane[base_y + xs[2] * ch_usize + lane_usize];
        let p3 = plane[base_y + xs[3] * ch_usize + lane_usize];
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

pub(super) fn dct2d_fwd_8x8(input: &[f32; 64]) -> [f32; 64] {
    let mut tmp = [0.0_f32; 64];
    for row in 0..8_usize {
        for freq_u in 0..8_usize {
            let mut sum = 0.0_f32;
            for col in 0..8_usize {
                sum = DCT8_BASIS[freq_u * 8 + col].mul_add(input[row * 8 + col], sum);
            }
            tmp[row * 8 + freq_u] = sum;
        }
    }

    let mut out = [0.0_f32; 64];
    for freq_v in 0..8_usize {
        for freq_u in 0..8_usize {
            let mut sum = 0.0_f32;
            for row in 0..8_usize {
                sum = DCT8_BASIS[freq_v * 8 + row].mul_add(tmp[row * 8 + freq_u], sum);
            }
            out[freq_v * 8 + freq_u] = sum;
        }
    }

    out
}

pub(super) fn dct2d_inv_8x8(coeffs: &[f32; 64]) -> [f32; 64] {
    let mut tmp = [0.0_f32; 64];
    for freq_v in 0..8_usize {
        for pos_u in 0..8_usize {
            let mut sum = 0.0_f32;
            for freq_u in 0..8_usize {
                sum = DCT8_BASIS[freq_u * 8 + pos_u].mul_add(coeffs[freq_v * 8 + freq_u], sum);
            }
            tmp[freq_v * 8 + pos_u] = sum;
        }
    }

    let mut out = [0.0_f32; 64];
    for pos_v in 0..8_usize {
        for pos_u in 0..8_usize {
            let mut sum = 0.0_f32;
            for freq_v in 0..8_usize {
                sum = DCT8_BASIS[freq_v * 8 + pos_v].mul_add(tmp[freq_v * 8 + pos_u], sum);
            }
            out[pos_v * 8 + pos_u] = sum;
        }
    }

    out
}

/// Exact CPU reference for Pass 1 (`nl4d_wiener_filter`).
pub(super) fn cpu_wiener_filter(
    geom: &WienerGeometry,
    preset: WienerPreset,
    centre_slot: u32,
    frames: &[f32],
    subpixel_mv: &[f32],
    confidence: &[f32],
    neighbour_slots: &[u32],
) -> Vec<f32> {
    let channels = geom.channels as usize;
    let total_blocks = (geom.blocks_x * geom.blocks_y) as usize;
    let mut filtered_blocks = vec![0.0_f32; total_blocks * BLOCK_PIXELS as usize * channels];
    if geom.neighbours == 0 {
        return filtered_blocks;
    }

    let frame_elems = (geom.width * geom.height * geom.channels) as usize;
    let centre_base = centre_slot as usize * frame_elems;
    let active_any = neighbour_slots
        .iter()
        .take(geom.neighbours as usize)
        .any(|&slot| slot != u32::MAX);
    if !active_any {
        return filtered_blocks;
    }

    let th_sq = preset.th_gate * preset.th_gate;
    let max_x = geom.width as i32 - 1;
    let max_y = geom.height as i32 - 1;

    for by in 0..geom.blocks_y {
        for bx in 0..geom.blocks_x {
            let block_idx = (by * geom.blocks_x + bx) as usize;
            let origin_x = (bx * STEP) as i32 - HALF_MARGIN;
            let origin_y = (by * STEP) as i32 - HALF_MARGIN;

            let mut valid_buf = [0.0_f32; 64];
            let mut t_raw = [[0.0_f32; 64]; 2];
            for local_v in 0..BLOCK {
                for local_u in 0..BLOCK {
                    let tid = (local_v * BLOCK + local_u) as usize;
                    let px = origin_x + local_u as i32;
                    let py = origin_y + local_v as i32;
                    let in_frame = px >= 0 && px < geom.width as i32 && py >= 0 && py < geom.height as i32;
                    if in_frame {
                        valid_buf[tid] = 1.0;
                    }

                    let cpx = px.clamp(0, max_x) as usize;
                    let cpy = py.clamp(0, max_y) as usize;
                    let centre_pixel = centre_base + (cpy * geom.width as usize + cpx) * channels;
                    for lane in 0..channels {
                        t_raw[lane][tid] = frames[centre_pixel + lane];
                    }
                }
            }

            let valid_count = reduce_sum_64(valid_buf);
            let inv_valid = 1.0 / valid_count;

            let cell_x0 = (bx * STEP) as f32;
            let cell_x1 = ((bx * STEP + (STEP - 1)).min(geom.width - 1)) as f32;
            let center_x = 0.5 * (cell_x0 + cell_x1);

            let cell_y0 = (by * STEP) as f32;
            let cell_y1 = ((by * STEP + (STEP - 1)).min(geom.height - 1)) as f32;
            let center_y = 0.5 * (cell_y0 + cell_y1);

            let mut g_sum = 0.0_f32;
            let mut g_sq_sum = 0.0_f32;
            let mut res_acc = [[0.0_f32; 64]; 2];

            for nb_k in 0..geom.neighbours as usize {
                let slot = neighbour_slots[nb_k];
                if slot == u32::MAX {
                    continue;
                }

                let mv_in = nb_k * geom.mv_stride as usize + block_idx * 2;
                let vx0 = subpixel_mv[mv_in];
                let vy0 = subpixel_mv[mv_in + 1];
                let conf = confidence[nb_k * geom.conf_stride as usize + block_idx];

                let seed_valid = conf > CONF_HARD_OCCLUSION
                    && is_center_in_bounds(center_x, center_y, vx0, vy0, geom.width, geom.height);
                if !seed_valid {
                    continue;
                }

                let plane_base = slot as usize * frame_elems;
                let mut diff_vals = [[0.0_f32; 64]; 2];
                let mut sq_diff0 = [0.0_f32; 64];
                let mut sq_diff1 = [0.0_f32; 64];

                for local_v in 0..BLOCK {
                    for local_u in 0..BLOCK {
                        let tid = (local_v * BLOCK + local_u) as usize;
                        let px = origin_x + local_u as i32;
                        let py = origin_y + local_v as i32;
                        let in_frame =
                            px >= 0 && px < geom.width as i32 && py >= 0 && py < geom.height as i32;
                        let cpx = px.clamp(0, max_x) as f32;
                        let cpy = py.clamp(0, max_y) as f32;
                        let sx = cpx + vx0;
                        let sy = cpy + vy0;

                        for lane in 0..channels {
                            let sample = sample_catmull_rom_plane(
                                frames,
                                plane_base,
                                geom.width,
                                geom.height,
                                geom.channels,
                                lane as u32,
                                sx,
                                sy,
                            );
                            let diff = sample - t_raw[lane][tid];
                            diff_vals[lane][tid] = diff;
                            if in_frame {
                                if lane == 0 {
                                    sq_diff0[tid] = diff * diff;
                                } else {
                                    sq_diff1[tid] = diff * diff;
                                }
                            }
                        }
                    }
                }

                let sum0 = reduce_sum_64(sq_diff0);
                let sum1 = reduce_sum_64(sq_diff1);
                let mse = if channels > 1 {
                    (sum0 * inv_valid).max(sum1 * inv_valid)
                } else {
                    sum0 * inv_valid
                };

                let g_n = if mse < th_sq {
                    let ratio = mse / th_sq;
                    1.0 - ratio * ratio
                } else {
                    0.0
                };

                if g_n > 0.0 {
                    g_sum += g_n;
                    g_sq_sum = g_n.mul_add(g_n, g_sq_sum);
                    for lane in 0..channels {
                        for tid in 0..64 {
                            res_acc[lane][tid] = g_n.mul_add(diff_vals[lane][tid], res_acc[lane][tid]);
                        }
                    }
                }
            }

            if g_sum == 0.0 {
                continue;
            }

            let inv_w = 1.0 / (1.0 + g_sum);
            let mut spec_bar = [[0.0_f32; 64]; 2];
            for lane in 0..channels {
                let mut d_bar = [0.0_f32; 64];
                for tid in 0..64 {
                    d_bar[tid] = res_acc[lane][tid] * inv_w;
                }
                spec_bar[lane] = dct2d_fwd_8x8(&d_bar);
            }

            let var_scale = g_sum.mul_add(g_sum, g_sq_sum) * (inv_w * inv_w);
            let mut delta_dct = [[0.0_f32; 64]; 2];

            for (freq_v, &scale_v) in SPATIAL_SCALE_8.iter().enumerate() {
                for (freq_u, &scale_u) in SPATIAL_SCALE_8.iter().enumerate() {
                    let tid = freq_v * 8 + freq_u;
                    let sig_eff = preset.sigma_ac * scale_u * scale_v;
                    let sig_sq = var_scale * (sig_eff * sig_eff);

                    let energy = if channels > 1 {
                        0.5 * spec_bar[0][tid].mul_add(spec_bar[0][tid], spec_bar[1][tid] * spec_bar[1][tid])
                    } else {
                        spec_bar[0][tid] * spec_bar[0][tid]
                    };

                    let wiener_w = if energy > sig_sq {
                        (energy - sig_sq) / energy
                    } else {
                        0.0
                    };
                    let alpha = preset.ac_damp * (1.0 - wiener_w);

                    for lane in 0..channels {
                        delta_dct[lane][tid] = alpha * spec_bar[lane][tid];
                    }
                }
            }

            for (lane, lane_dct) in delta_dct.iter().enumerate().take(channels) {
                let delta_px = dct2d_inv_8x8(lane_dct);
                for (tid, &delta_val) in delta_px.iter().enumerate() {
                    let out_idx = (block_idx * 64 + tid) * channels + lane;
                    filtered_blocks[out_idx] = delta_val;
                }
            }
        }
    }

    filtered_blocks
}

/// Exact CPU reference for Pass 2 (`nl4d_wiener_overlap`).
pub(super) fn cpu_wiener_overlap(
    geom: &WienerGeometry,
    centre_slot: u32,
    frames: &[f32],
    filtered_blocks: &[f32],
    neighbour_slots: &[u32],
) -> Vec<f32> {
    let channels = geom.channels as usize;
    let frame_elems = (geom.width * geom.height * geom.channels) as usize;
    let centre_base = centre_slot as usize * frame_elems;
    let mut output = vec![0.0_f32; frame_elems];

    let has_active = neighbour_slots
        .iter()
        .take(geom.neighbours as usize)
        .any(|&slot| slot != u32::MAX);

    for py in 0..geom.height {
        for px in 0..geom.width {
            let out_pixel = (py * geom.width + px) as usize * channels;
            if !has_active {
                for lane in 0..channels {
                    output[out_pixel + lane] = frames[centre_base + out_pixel + lane];
                }
                continue;
            }

            let bx_hi = ((px + HALF_MARGIN as u32) >> 2) as i32;
            let bx_lo = bx_hi - 1;
            let by_hi = ((py + HALF_MARGIN as u32) >> 2) as i32;
            let by_lo = by_hi - 1;

            let mut delta_acc = [0.0_f32; 2];
            let mut has_delta = [false; 2];
            let mut win_sum = 0.0_f32;

            for dy in 0..2_i32 {
                let by_i = by_lo + dy;
                if by_i < 0 || by_i >= geom.blocks_y as i32 {
                    continue;
                }

                let by = by_i as u32;
                let local_v = (py as i32 - (by as i32 * STEP as i32 - HALF_MARGIN)) as u32;
                let wy = RAISED_SINE_8[local_v as usize];

                for dx in 0..2_i32 {
                    let bx_i = bx_lo + dx;
                    if bx_i < 0 || bx_i >= geom.blocks_x as i32 {
                        continue;
                    }

                    let bx = bx_i as u32;
                    let local_u = (px as i32 - (bx as i32 * STEP as i32 - HALF_MARGIN)) as u32;
                    let spatial_w = RAISED_SINE_8[local_u as usize] * wy;
                    win_sum += spatial_w;

                    let block_idx = (by * geom.blocks_x + bx) as usize;
                    let tid = (local_v * BLOCK + local_u) as usize;
                    let blk_base = (block_idx * 64 + tid) * channels;

                    for lane in 0..channels {
                        let delta = filtered_blocks[blk_base + lane];
                        if delta != 0.0 {
                            has_delta[lane] = true;
                            delta_acc[lane] = spatial_w.mul_add(delta, delta_acc[lane]);
                        }
                    }
                }
            }

            let inv_win = 1.0 / win_sum;
            for lane in 0..channels {
                let current = frames[centre_base + out_pixel + lane];
                output[out_pixel + lane] = if has_delta[lane] {
                    delta_acc[lane].mul_add(inv_win, current).clamp(0.0, 1.0)
                } else {
                    current
                };
            }
        }
    }

    output
}

/// Runs both CPU Wiener passes and returns the reconstructed frame.
pub(crate) fn cpu_wiener(
    geom: &WienerGeometry,
    preset: WienerPreset,
    centre_slot: u32,
    frames: &[f32],
    subpixel_mv: &[f32],
    confidence: &[f32],
    neighbour_slots: &[u32],
) -> Vec<f32> {
    let filtered = cpu_wiener_filter(
        geom,
        preset,
        centre_slot,
        frames,
        subpixel_mv,
        confidence,
        neighbour_slots,
    );
    cpu_wiener_overlap(geom, centre_slot, frames, &filtered, neighbour_slots)
}

/// Uploads inputs, runs both GPU Wiener passes, and downloads `filtered_blocks` and `output`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors launch_wiener inputs for GPU test helper"
)]
pub(super) fn run_gpu_wiener(
    client: &GpuClient,
    geom: &WienerGeometry,
    preset: WienerPreset,
    centre_slot: u32,
    frames: &[f32],
    subpixel_mv: &[f32],
    confidence: &[f32],
    neighbour_slots: &[u32],
) -> GpuWienerOutput {
    let frames_gpu = client.upload(frames).expect("upload frames");
    let mv_upload = if subpixel_mv.is_empty() {
        vec![0.0_f32; 1]
    } else {
        subpixel_mv.to_vec()
    };
    let conf_upload = if confidence.is_empty() {
        vec![0.0_f32; 1]
    } else {
        confidence.to_vec()
    };
    let slots_upload = if neighbour_slots.is_empty() {
        vec![u32::MAX; 1]
    } else {
        neighbour_slots.to_vec()
    };

    let mv_gpu = client.upload(&mv_upload).expect("upload subpixel_mv");
    let conf_gpu = client.upload(&conf_upload).expect("upload confidence");
    let slots_gpu = client.upload(&slots_upload).expect("upload neighbour_slots");

    let filtered_elems = if geom.neighbours == 0 {
        1
    } else {
        (geom.blocks_x * geom.blocks_y) as usize * BLOCK_PIXELS as usize * geom.channels as usize
    };
    let filtered_gpu = client
        .upload(&vec![f32::from_bits(0x3f80_0000); filtered_elems])
        .expect("alloc filtered_blocks");

    let out_elems = (geom.width * geom.height * geom.channels) as usize;
    let output_gpu = client.upload(&vec![0.0_f32; out_elems]).expect("alloc output");

    launch_wiener(
        client,
        geom,
        preset,
        centre_slot,
        WienerBindings {
            frames: frames_gpu.whole(),
            subpixel_mv: mv_gpu.whole(),
            confidence: conf_gpu.whole(),
            neighbour_slots: slots_gpu.whole(),
            filtered_blocks: filtered_gpu.whole(),
            output: output_gpu.whole(),
        },
    )
    .expect("launch_wiener");

    let filtered_blocks = client.read(&filtered_gpu).expect("read filtered_blocks");
    let output = client.read(&output_gpu).expect("read output");

    GpuWienerOutput {
        filtered_blocks,
        output,
    }
}

/// Runs GPU and CPU Wiener references and asserts both passes agree within `tol`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors launch_wiener inputs plus parity tolerance"
)]
pub(super) fn assert_wiener_gpu_cpu_parity(
    client: &GpuClient,
    geom: &WienerGeometry,
    preset: WienerPreset,
    centre_slot: u32,
    frames: &[f32],
    subpixel_mv: &[f32],
    confidence: &[f32],
    neighbour_slots: &[u32],
    tol: f32,
    label: &str,
) -> GpuWienerOutput {
    let gpu = run_gpu_wiener(
        client,
        geom,
        preset,
        centre_slot,
        frames,
        subpixel_mv,
        confidence,
        neighbour_slots,
    );
    let cpu_filtered = cpu_wiener_filter(
        geom,
        preset,
        centre_slot,
        frames,
        subpixel_mv,
        confidence,
        neighbour_slots,
    );
    let cpu_out = cpu_wiener_overlap(geom, centre_slot, frames, &cpu_filtered, neighbour_slots);

    if geom.neighbours > 0 {
        assert_eq!(
            gpu.filtered_blocks.len(),
            cpu_filtered.len(),
            "{label}: filtered_blocks len mismatch"
        );
        for (idx, (&gpu_val, &cpu_val)) in gpu.filtered_blocks.iter().zip(cpu_filtered.iter()).enumerate() {
            let diff = (gpu_val - cpu_val).abs();
            assert!(
                diff <= tol,
                "{label}: filtered_blocks[{idx}] gpu={gpu_val} cpu={cpu_val} diff={diff} > {tol}"
            );
        }
    }

    assert_eq!(gpu.output.len(), cpu_out.len(), "{label}: output len mismatch");
    for (idx, (&gpu_val, &cpu_val)) in gpu.output.iter().zip(cpu_out.iter()).enumerate() {
        let diff = (gpu_val - cpu_val).abs();
        assert!(
            diff <= tol,
            "{label}: output[{idx}] gpu={gpu_val} cpu={cpu_val} diff={diff} > {tol}"
        );
    }

    gpu
}
