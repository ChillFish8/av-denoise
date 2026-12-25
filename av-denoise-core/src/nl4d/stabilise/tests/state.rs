use crate::engine::align::StorageAlign;
use crate::gpu::WORD_BYTES;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::stabilise::kernels::{
    StabiliseBlendBindings,
    StabiliseGeometry,
    StabiliseWeightsBindings,
    launch_stabilise_blend,
    launch_stabilise_weights,
};
use crate::nl4d::stabilise::{StabilisePreset, Stabiliser, StabilizeStrength, stabilise_buffer_sizes};
use crate::testing::test_gpu_client;

const BLOCK: u32 = 8;
const STEP: u32 = 4;

const WINDOW_WEIGHTS: [f32; 8] = [
    0.038_060_234,
    0.308_658_27,
    0.691_341_7,
    0.961_939_75,
    0.961_939_75,
    0.691_341_7,
    0.308_658_27,
    0.038_060_234,
];

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the shader helper signature directly for parity clarity"
)]
fn cpu_sample_bilinear(
    frames: &[f32],
    slot: u32,
    width: u32,
    height: u32,
    channels: u32,
    lane: u32,
    fx: f32,
    fy: f32,
) -> f32 {
    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;
    let clamped_x = fx.clamp(0.0, max_x);
    let clamped_y = fy.clamp(0.0, max_y);
    let floor_x = clamped_x.floor();
    let floor_y = clamped_y.floor();
    let frac_x = clamped_x - floor_x;
    let frac_y = clamped_y - floor_y;
    let x0 = floor_x as u32;
    let y0 = floor_y as u32;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);

    let slot_base = (slot * height) as usize;
    let w = width as usize;
    let c = channels as usize;
    let l = lane as usize;
    let row0 = (slot_base + y0 as usize) * w;
    let row1 = (slot_base + y1 as usize) * w;
    let p00 = frames[(row0 + x0 as usize) * c + l];
    let p10 = frames[(row0 + x1 as usize) * c + l];
    let p01 = frames[(row1 + x0 as usize) * c + l];
    let p11 = frames[(row1 + x1 as usize) * c + l];

    let top = (p10 - p00).mul_add(frac_x, p00);
    let bottom = (p11 - p01).mul_add(frac_x, p01);
    (bottom - top).mul_add(frac_y, top)
}

fn cpu_stabilise_weights(
    geom: &StabiliseGeometry,
    preset: StabilisePreset,
    centre_slot: u32,
    frames: &[f32],
    subpixel_mv: &[f32],
    confidence: &[f32],
    neighbour_slots: &[u32],
) -> Vec<f32> {
    let blocks = (geom.blocks_x * geom.blocks_y) as usize;
    let neighbours = geom.neighbours as usize;
    let mut out = vec![0.0_f32; neighbours * blocks];
    let th_sq = preset.th_mad * preset.th_mad;
    let inv_samples = 1.0 / (BLOCK * BLOCK * geom.channels) as f32;
    let last_x = geom.width - 1;
    let last_y = geom.height - 1;
    let centre_base = (centre_slot * geom.height) as usize;

    let one_minus_max = (1.0 - preset.max_blend).max(f32::MIN_POSITIVE);
    let cap = preset.max_blend / one_minus_max;

    for by in 0..geom.blocks_y {
        for bx in 0..geom.blocks_x {
            let block_idx = (by * geom.blocks_x + bx) as usize;
            let origin_x = bx * STEP;
            let origin_y = by * STEP;

            let mut raw = vec![0.0_f32; neighbours];
            let mut total_n = 0.0_f32;

            for (k, &slot) in neighbour_slots.iter().enumerate().take(neighbours) {
                let conf = confidence[k * geom.conf_stride as usize + block_idx];
                let mut weight = 0.0_f32;

                if slot != u32::MAX && conf >= preset.conf_floor {
                    let mv_idx = k * geom.mv_stride as usize + block_idx * 2;
                    let mv_x = subpixel_mv[mv_idx];
                    let mv_y = subpixel_mv[mv_idx + 1];
                    let mut sad = 0.0_f32;

                    for dy in 0..BLOCK {
                        let py = (origin_y + dy).min(last_y);
                        let fy = py as f32 + mv_y;
                        let centre_row = (centre_base + py as usize) * geom.width as usize;

                        for dx in 0..BLOCK {
                            let px = (origin_x + dx).min(last_x);
                            let fx = px as f32 + mv_x;
                            let centre_pixel = (centre_row + px as usize) * geom.channels as usize;

                            for lane in 0..geom.channels {
                                let c_val = frames[centre_pixel + lane as usize];
                                let n_val = cpu_sample_bilinear(
                                    frames,
                                    slot,
                                    geom.width,
                                    geom.height,
                                    geom.channels,
                                    lane,
                                    fx,
                                    fy,
                                );
                                sad += (c_val - n_val).abs();
                            }
                        }
                    }

                    let mad = sad * inv_samples;
                    if mad < preset.th_mad {
                        let mad_sq = mad * mad;
                        let denom = (th_sq + mad_sq).max(f32::MIN_POSITIVE);
                        weight = ((th_sq - mad_sq) / denom) * conf;
                    }
                }

                raw[k] = weight;
                total_n += weight;
            }

            let scale = if total_n > cap {
                preset.max_blend / total_n.max(f32::MIN_POSITIVE)
            } else {
                1.0 / (1.0 + total_n)
            };

            for (k, &r) in raw.iter().enumerate() {
                out[k * blocks + block_idx] = r * scale;
            }
        }
    }

    out
}

fn cpu_stabilise_blend(
    geom: &StabiliseGeometry,
    centre_slot: u32,
    frames: &[f32],
    subpixel_mv: &[f32],
    neighbour_slots: &[u32],
    block_weights: &[f32],
) -> Vec<f32> {
    let blocks = (geom.blocks_x * geom.blocks_y) as usize;
    let neighbours = geom.neighbours as usize;
    let last_bx = geom.blocks_x - 1;
    let last_by = geom.blocks_y - 1;
    let mut output = vec![0.0_f32; (geom.width * geom.height * geom.channels) as usize];

    for py in 0..geom.height {
        let by1 = (py / STEP).min(last_by);
        let by0 = if py >= STEP {
            ((py - STEP) / STEP).min(last_by)
        } else {
            0
        };

        for px in 0..geom.width {
            let bx1 = (px / STEP).min(last_bx);
            let bx0 = if px >= STEP {
                ((px - STEP) / STEP).min(last_bx)
            } else {
                0
            };

            let centre_pixel = ((centre_slot * geom.height + py) * geom.width + px) * geom.channels;
            let mut centre_val = [0.0_f32; 2];
            for lane in 0..geom.channels {
                centre_val[lane as usize] = frames[(centre_pixel + lane) as usize];
            }

            let mut acc = [0.0_f32; 2];
            let mut win_sum = 0.0_f32;
            let mut total_weight = 0.0_f32;

            for by in by0..=by1 {
                let uy = (py - by * STEP).min(BLOCK - 1);
                let wy = WINDOW_WEIGHTS[uy as usize];

                for bx in bx0..=bx1 {
                    let ux = (px - bx * STEP).min(BLOCK - 1);
                    let wx = WINDOW_WEIGHTS[ux as usize];
                    let win = wx * wy;
                    let block_idx = (by * geom.blocks_x + bx) as usize;

                    let mut block_sum = [0.0_f32; 2];
                    let mut weight_sum = 0.0_f32;

                    for (k, &slot) in neighbour_slots.iter().enumerate().take(neighbours) {
                        let w = block_weights[k * blocks + block_idx];
                        if w > 0.0 {
                            let mv_idx = k * geom.mv_stride as usize + block_idx * 2;
                            let mv_x = subpixel_mv[mv_idx];
                            let mv_y = subpixel_mv[mv_idx + 1];
                            let sx = px as f32 + mv_x;
                            let sy = py as f32 + mv_y;
                            weight_sum += w;

                            for lane in 0..geom.channels {
                                let sample = cpu_sample_bilinear(
                                    frames,
                                    slot,
                                    geom.width,
                                    geom.height,
                                    geom.channels,
                                    lane,
                                    sx,
                                    sy,
                                );
                                block_sum[lane as usize] = w.mul_add(sample, block_sum[lane as usize]);
                            }
                        }
                    }

                    total_weight += weight_sum;
                    let w_centre = (1.0 - weight_sum).max(0.0);
                    for lane in 0..geom.channels {
                        let blended = w_centre.mul_add(centre_val[lane as usize], block_sum[lane as usize]);
                        acc[lane as usize] = win.mul_add(blended, acc[lane as usize]);
                    }
                    win_sum += win;
                }
            }

            let inv_win = 1.0 / win_sum;
            let out_pixel = ((py * geom.width + px) * geom.channels) as usize;
            for lane in 0..geom.channels {
                output[out_pixel + lane as usize] = if total_weight > 0.0 {
                    acc[lane as usize] * inv_win
                } else {
                    centre_val[lane as usize]
                };
            }
        }
    }

    output
}

fn synthetic_frame(width: u32, height: u32, channels: u32, phase: f32, delta: f32) -> Vec<f32> {
    let mut frame = Vec::with_capacity((width * height * channels) as usize);
    for y in 0..height {
        for x in 0..width {
            let fx = x as f32 / width as f32;
            let fy = y as f32 / height as f32;
            for lane in 0..channels {
                let lane_offset = lane as f32 * 0.17;
                let base = 0.5
                    + 0.25 * (fx * std::f32::consts::TAU + phase + lane_offset).sin()
                    + 0.15 * (fy * 3.0 * std::f32::consts::PI - phase * 0.5).cos();
                let jitter = delta * (((x * 17 + y * 31 + lane * 13) % 11) as f32 / 10.0 - 0.5);
                frame.push((base + jitter).clamp(0.0, 1.0));
            }
        }
    }
    frame
}

fn build_parity_fields(
    blocks: usize,
    neighbours: usize,
    mv_stride: usize,
    conf_stride: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut subpixel_mv = vec![0.0_f32; neighbours * mv_stride];
    let mut confidence = vec![0.0_f32; neighbours * conf_stride];

    let mv_table: [(f32, f32); 4] = [(0.5, -0.25), (-0.75, 0.25), (0.25, 0.5), (-0.5, -0.75)];
    for k in 0..neighbours {
        let (base_x, base_y) = mv_table[k % mv_table.len()];
        for b in 0..blocks {
            let tweak = ((b % 5) as f32 - 2.0) * 0.125;
            let mv_idx = k * mv_stride + b * 2;
            subpixel_mv[mv_idx] = base_x + tweak;
            subpixel_mv[mv_idx + 1] = base_y - tweak;

            // Mix confidences above and below conf_floor = 0.30.
            let conf = match (b + k) % 4 {
                0 => 0.10,
                1 => 0.35,
                2 => 0.72,
                _ => 0.95,
            };
            confidence[k * conf_stride + b] = conf;
        }
    }

    (subpixel_mv, confidence)
}

fn assert_kernel_parity(width: u32, height: u32, channels: u32) {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let grid = fine_motion_ctx(width, height, 0, align);
    let temporal_radius = 2_u32;
    let ring_frames = 2 * temporal_radius + 1;
    let neighbours = 2 * temporal_radius;

    let geom = StabiliseGeometry {
        width,
        height,
        channels,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        neighbours,
        mv_stride: grid.mv_stride(),
        conf_stride: grid.conf_stride(),
        ring_frames,
    };

    let preset = StabilizeStrength::Medium.preset();
    let centre_slot = 2_u32;
    // Include one inactive lag (u32::MAX).
    let neighbour_slots = vec![0_u32, 1_u32, 3_u32, u32::MAX];

    let mut frames = Vec::with_capacity((ring_frames * width * height * channels) as usize);
    for slot in 0..ring_frames {
        let delta = if slot == centre_slot {
            0.0
        } else {
            0.008 * (slot as f32 + 1.0)
        };
        let frame = synthetic_frame(width, height, channels, 0.2, delta);
        frames.extend_from_slice(&frame);
    }

    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let (subpixel_mv, confidence) = build_parity_fields(
        blocks,
        neighbours as usize,
        grid.mv_stride() as usize,
        grid.conf_stride() as usize,
    );

    let cpu_weights = cpu_stabilise_weights(
        &geom,
        preset,
        centre_slot,
        &frames,
        &subpixel_mv,
        &confidence,
        &neighbour_slots,
    );
    let cpu_out = cpu_stabilise_blend(
        &geom,
        centre_slot,
        &frames,
        &subpixel_mv,
        &neighbour_slots,
        &cpu_weights,
    );

    let frames_gpu = client.upload(&frames).unwrap();
    let mv_gpu = client.upload(&subpixel_mv).unwrap();
    let conf_gpu = client.upload(&confidence).unwrap();
    let slots_gpu = client.upload(&neighbour_slots).unwrap();
    let weights_bytes = (neighbours as u64) * (blocks as u64) * WORD_BYTES;
    let weights_gpu = client.alloc(weights_bytes).unwrap();
    let out_bytes = u64::from(width * height * channels) * WORD_BYTES;
    let out_gpu = client.alloc(out_bytes).unwrap();

    launch_stabilise_weights(
        &client,
        &geom,
        preset,
        centre_slot,
        StabiliseWeightsBindings {
            frames: frames_gpu.whole(),
            subpixel_mv: mv_gpu.whole(),
            confidence: conf_gpu.whole(),
            neighbour_slots: slots_gpu.whole(),
            block_weights: weights_gpu.whole(),
        },
    )
    .unwrap();

    launch_stabilise_blend(
        &client,
        &geom,
        centre_slot,
        StabiliseBlendBindings {
            frames: frames_gpu.whole(),
            subpixel_mv: mv_gpu.whole(),
            neighbour_slots: slots_gpu.whole(),
            block_weights: weights_gpu.whole(),
            output: out_gpu.whole(),
        },
    )
    .unwrap();

    let gpu_weights: Vec<f32> = client.read(&weights_gpu).unwrap();
    let gpu_out: Vec<f32> = client.read(&out_gpu).unwrap();

    let max_weight_diff = cpu_weights
        .iter()
        .zip(gpu_weights.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_weight_diff < 1e-5,
        "{width}x{height} c={channels} weight max_abs_diff={max_weight_diff}"
    );

    let max_out_diff = cpu_out
        .iter()
        .zip(gpu_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_out_diff < 1e-5,
        "{width}x{height} c={channels} output max_abs_diff={max_out_diff}"
    );
}

#[test]
fn luma_parity_64x48() {
    assert_kernel_parity(64, 48, 1);
}

#[test]
fn chroma_parity_64x48() {
    assert_kernel_parity(64, 48, 2);
}

#[test]
fn non_multiple_borders_37x29_luma_and_chroma() {
    assert_kernel_parity(37, 29, 1);
    assert_kernel_parity(37, 29, 2);
}

#[test]
fn zero_confidence_and_above_th_mad_rejection_bit_identical() {
    let client = test_gpu_client();
    let width = 37_u32;
    let height = 29_u32;
    let channels = 2_u32;
    let align = StorageAlign::from_gpu_client(&client);
    let grid = fine_motion_ctx(width, height, 0, align);
    let temporal_radius = 1_u32;
    let ring_frames = 2 * temporal_radius + 1;
    let neighbours = 2 * temporal_radius;

    let geom = StabiliseGeometry {
        width,
        height,
        channels,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        neighbours,
        mv_stride: grid.mv_stride(),
        conf_stride: grid.conf_stride(),
        ring_frames,
    };

    let preset = StabilizeStrength::Medium.preset();
    let centre_slot = 1_u32;
    let neighbour_slots = vec![0_u32, 2_u32];

    let centre_frame = synthetic_frame(width, height, channels, 0.4, 0.01);
    // Neighbour 0 has high difference (well above th_mad), neighbour 2 has zero confidence.
    let far_frame: Vec<f32> = centre_frame.iter().map(|&v| (v + 0.5) % 1.0).collect();
    let near_frame = synthetic_frame(width, height, channels, 0.4, 0.002);

    let mut frames = Vec::with_capacity(centre_frame.len() * ring_frames as usize);
    frames.extend_from_slice(&far_frame);
    frames.extend_from_slice(&centre_frame);
    frames.extend_from_slice(&near_frame);

    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let mv = vec![0.0_f32; neighbours as usize * grid.mv_stride() as usize];
    let mut conf = vec![0.0_f32; neighbours as usize * grid.conf_stride() as usize];
    // Neighbour 0: high confidence, rejected by MAD > th_mad.
    conf[..blocks].fill(1.0);
    // Neighbour 1: zero confidence, rejected by conf < conf_floor.

    let frames_gpu = client.upload(&frames).unwrap();
    let mv_gpu = client.upload(&mv).unwrap();
    let conf_gpu = client.upload(&conf).unwrap();
    let slots_gpu = client.upload(&neighbour_slots).unwrap();
    let weights_gpu = client
        .alloc((neighbours as u64) * (blocks as u64) * WORD_BYTES)
        .unwrap();
    let out_gpu = client
        .alloc(u64::from(width * height * channels) * WORD_BYTES)
        .unwrap();

    launch_stabilise_weights(
        &client,
        &geom,
        preset,
        centre_slot,
        StabiliseWeightsBindings {
            frames: frames_gpu.whole(),
            subpixel_mv: mv_gpu.whole(),
            confidence: conf_gpu.whole(),
            neighbour_slots: slots_gpu.whole(),
            block_weights: weights_gpu.whole(),
        },
    )
    .unwrap();

    launch_stabilise_blend(
        &client,
        &geom,
        centre_slot,
        StabiliseBlendBindings {
            frames: frames_gpu.whole(),
            subpixel_mv: mv_gpu.whole(),
            neighbour_slots: slots_gpu.whole(),
            block_weights: weights_gpu.whole(),
            output: out_gpu.whole(),
        },
    )
    .unwrap();

    let gpu_weights: Vec<f32> = client.read(&weights_gpu).unwrap();
    assert!(
        gpu_weights.iter().all(|&w| w.to_bits() == 0),
        "all weights must be exactly 0.0 when rejected"
    );

    let gpu_out: Vec<f32> = client.read(&out_gpu).unwrap();
    for (idx, (&got, &expected)) in gpu_out.iter().zip(centre_frame.iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "sample {idx} differed: got {got} ({:#x}), expected {expected} ({:#x})",
            got.to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn identical_frames_stay_unchanged() {
    let client = test_gpu_client();
    let width = 64_u32;
    let height = 48_u32;
    let channels = 1_u32;
    let align = StorageAlign::from_gpu_client(&client);
    let grid = fine_motion_ctx(width, height, 0, align);
    let temporal_radius = 2_u32;
    let ring_frames = 2 * temporal_radius + 1;
    let neighbours = 2 * temporal_radius;

    let geom = StabiliseGeometry {
        width,
        height,
        channels,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        neighbours,
        mv_stride: grid.mv_stride(),
        conf_stride: grid.conf_stride(),
        ring_frames,
    };

    let preset = StabilizeStrength::VeryHigh.preset();
    let centre_slot = 2_u32;
    let neighbour_slots = vec![0_u32, 1_u32, 3_u32, 4_u32];

    let frame = synthetic_frame(width, height, channels, 0.7, 0.0);
    let mut frames = Vec::with_capacity(frame.len() * ring_frames as usize);
    for _ in 0..ring_frames {
        frames.extend_from_slice(&frame);
    }

    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let mv = vec![0.0_f32; neighbours as usize * grid.mv_stride() as usize];
    let conf = vec![1.0_f32; neighbours as usize * grid.conf_stride() as usize];

    let frames_gpu = client.upload(&frames).unwrap();
    let mv_gpu = client.upload(&mv).unwrap();
    let conf_gpu = client.upload(&conf).unwrap();
    let slots_gpu = client.upload(&neighbour_slots).unwrap();
    let weights_gpu = client
        .alloc((neighbours as u64) * (blocks as u64) * WORD_BYTES)
        .unwrap();
    let out_gpu = client
        .alloc(u64::from(width * height * channels) * WORD_BYTES)
        .unwrap();

    launch_stabilise_weights(
        &client,
        &geom,
        preset,
        centre_slot,
        StabiliseWeightsBindings {
            frames: frames_gpu.whole(),
            subpixel_mv: mv_gpu.whole(),
            confidence: conf_gpu.whole(),
            neighbour_slots: slots_gpu.whole(),
            block_weights: weights_gpu.whole(),
        },
    )
    .unwrap();

    launch_stabilise_blend(
        &client,
        &geom,
        centre_slot,
        StabiliseBlendBindings {
            frames: frames_gpu.whole(),
            subpixel_mv: mv_gpu.whole(),
            neighbour_slots: slots_gpu.whole(),
            block_weights: weights_gpu.whole(),
            output: out_gpu.whole(),
        },
    )
    .unwrap();

    let gpu_out: Vec<f32> = client.read(&out_gpu).unwrap();
    let max_diff = gpu_out
        .iter()
        .zip(frame.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-6, "identical frames max_abs_diff={max_diff}");
}

#[test]
fn stabiliser_ring_head_steady_tail_and_priming() {
    let client = test_gpu_client();
    let width = 37_u32;
    let height = 29_u32;
    let channels = 1_u32;
    let temporal_radius = 1_u32;
    let align = StorageAlign::from_gpu_client(&client);
    let grid = fine_motion_ctx(width, height, 0, align);

    let sizes = stabilise_buffer_sizes(width, height, channels, temporal_radius, &grid);
    assert!(!sizes.is_empty());
    for (name, len) in &sizes {
        let count = len.unwrap_or_else(|| panic!("overflowed buffer size for {name}"));
        assert!(count > 0, "expected positive size for {name}");
    }

    let mut stabiliser = Stabiliser::new(
        &client,
        StabilizeStrength::Medium,
        width,
        height,
        channels,
        temporal_radius,
        &grid,
    )
    .unwrap();

    assert!(!stabiliser.can_emit());
    assert_eq!(stabiliser.pending_len(), 0);
    assert!(stabiliser.stabilise_next(&client).unwrap().is_none());

    let ring_frames = 2 * temporal_radius + 1;
    let neighbours = 2 * temporal_radius;
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    let (mv, conf) = build_parity_fields(
        blocks,
        neighbours as usize,
        grid.mv_stride() as usize,
        grid.conf_stride() as usize,
    );
    let mv_gpu = client.upload(&mv).unwrap();
    let conf_gpu = client.upload(&conf).unwrap();

    let total_frames = 4_u32;
    let host_frames: Vec<Vec<f32>> = (0..total_frames)
        .map(|f| synthetic_frame(width, height, channels, 0.3, 0.005 * (f as f32 + 1.0)))
        .collect();

    let geom = StabiliseGeometry {
        width,
        height,
        channels,
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        neighbours,
        mv_stride: grid.mv_stride(),
        conf_stride: grid.conf_stride(),
        ring_frames,
    };
    let preset = StabilizeStrength::Medium.preset();

    let mut emitted = Vec::new();
    for f in 0..total_frames {
        stabiliser.save_fields(&client, f, &mv_gpu, &conf_gpu).unwrap();
        let frame_gpu = client.upload(&host_frames[f as usize]).unwrap();
        stabiliser.push_denoised(&client, f, &frame_gpu).unwrap();
        if stabiliser.can_emit() {
            let (idx, out_buf) = stabiliser.stabilise_next(&client).unwrap().unwrap();
            let pixels: Vec<f32> = client.read(&out_buf).unwrap();
            emitted.push((idx, pixels));
        }
    }
    while let Some((idx, out_buf)) = stabiliser.stabilise_next(&client).unwrap() {
        let pixels: Vec<f32> = client.read(&out_buf).unwrap();
        emitted.push((idx, pixels));
    }

    assert_eq!(emitted.len(), total_frames as usize);
    for (f, (emitted_idx, gpu_out)) in emitted.iter().enumerate() {
        assert_eq!(*emitted_idx, f as u32);
        // Build the ring snapshot matching what was resident when frame f was stabilised.
        let max_res = (f as u32 + temporal_radius).min(total_frames - 1);
        let min_res = max_res.saturating_sub(ring_frames - 1);
        let mut ring = vec![0.0_f32; (ring_frames * width * height * channels) as usize];
        let frame_len = (width * height * channels) as usize;
        for rf in min_res..=max_res {
            let slot = (rf % ring_frames) as usize;
            ring[slot * frame_len..(slot + 1) * frame_len].copy_from_slice(&host_frames[rf as usize]);
        }
        let centre_slot = (f as u32) % ring_frames;
        let prev_slot = if f > 0 && (f as u32 - 1) >= min_res {
            (f as u32 - 1) % ring_frames
        } else {
            u32::MAX
        };
        let next_slot = if (f as u32 + 1) <= max_res {
            (f as u32 + 1) % ring_frames
        } else {
            u32::MAX
        };
        let slots = [prev_slot, next_slot];
        let w = cpu_stabilise_weights(&geom, preset, centre_slot, &ring, &mv, &conf, &slots);
        let expected = cpu_stabilise_blend(&geom, centre_slot, &ring, &mv, &slots, &w);

        let max_diff = gpu_out
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-5, "stream frame {f} max_abs_diff={max_diff}");
    }

    // Verify reset and push_priming_denoised.
    stabiliser.reset();
    assert_eq!(stabiliser.pending_len(), 0);
    assert!(!stabiliser.can_emit());

    let prime_gpu = client.upload(&host_frames[0]).unwrap();
    stabiliser.push_priming_denoised(&client, 0, &prime_gpu).unwrap();
    assert_eq!(stabiliser.pending_len(), 0);
    assert!(!stabiliser.can_emit());

    stabiliser.save_fields(&client, 1, &mv_gpu, &conf_gpu).unwrap();
    let f1_gpu = client.upload(&host_frames[1]).unwrap();
    stabiliser.push_denoised(&client, 1, &f1_gpu).unwrap();
    assert_eq!(stabiliser.pending_len(), 1);

    let (idx, out_buf) = stabiliser.stabilise_next(&client).unwrap().unwrap();
    assert_eq!(idx, 1);
    let gpu_out: Vec<f32> = client.read(&out_buf).unwrap();

    // Frame 1 should have frame 0 (primed) as lag -1 and u32::MAX as lag +1.
    let mut ring = vec![0.0_f32; (ring_frames * width * height * channels) as usize];
    let frame_len = (width * height * channels) as usize;
    ring[0..frame_len].copy_from_slice(&host_frames[0]);
    ring[frame_len..2 * frame_len].copy_from_slice(&host_frames[1]);
    let slots = [0_u32, u32::MAX];
    let w = cpu_stabilise_weights(&geom, preset, 1, &ring, &mv, &conf, &slots);
    let expected = cpu_stabilise_blend(&geom, 1, &ring, &mv, &slots, &w);
    let max_diff = gpu_out
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-5, "primed frame 1 max_abs_diff={max_diff}");
}
