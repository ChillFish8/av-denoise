use std::mem::size_of;

use super::synthetic::ar_field;
use crate::gpu::{Device, GpuClient};
use crate::grain::consts::{
    AR_COEFFS,
    CLIP_HIGH,
    CLIP_LOW,
    FRAME_REMOVED_LEN,
    GrainGeometry,
    REMOVED_BIN_WORDS,
    REMOVED_BINS,
    REMOVED_PARTIAL_LEN,
    cell_count,
};
use crate::grain::kernels::{GrainFrame, RemovedBuffers, RemovedPlan, run_grain_removed_plan};

fn test_gpu_client() -> GpuClient {
    GpuClient::open(Device::default()).expect("open Vulkan GPU client for removed-grain tests")
}

fn white_field(width: usize, height: usize, sigma: f64, seed: u64) -> Vec<f64> {
    let unit = ar_field(&[0.0; AR_COEFFS], width, height, seed);
    unit.into_iter().map(|sample| sample * sigma).collect()
}

#[test]
fn gpu_removed_measure_recovers_per_luma_bin_variance_on_smooth_bands() {
    let client = test_gpu_client();
    let width = 256_u32;
    let height = 192_u32;
    let band_h = 48_u32;
    let pixels = (width * height) as usize;

    let bands: [(f32, f64, usize); 4] = [
        (32.0 / 255.0, 2.0 / 255.0, 2),
        (96.0 / 255.0, 4.0 / 255.0, 6),
        (160.0 / 255.0, 6.0 / 255.0, 10),
        (224.0 / 255.0, 3.0 / 255.0, 14),
    ];

    let unit_noise = white_field(width as usize, height as usize, 1.0, 701);
    let mut input = vec![0.0_f32; pixels];
    let mut output = vec![0.0_f32; pixels];

    for py in 0..height {
        let band_idx = (py / band_h) as usize;
        let (clean_level, sigma, _) = bands[band_idx];
        for px in 0..width {
            let idx = (py * width + px) as usize;
            output[idx] = clean_level;
            input[idx] = clean_level + (unit_noise[idx] * sigma) as f32;
        }
    }

    let input_buf = client.upload(&input).expect("upload input");
    let out_buf = client.upload(&output).expect("upload out");
    let cells = cell_count(width, height) as usize;
    let partials_buf = client
        .alloc((cells * REMOVED_PARTIAL_LEN * size_of::<f32>()) as u64)
        .expect("alloc partials");
    let removed_buf = client
        .upload(&[0.0_f32; FRAME_REMOVED_LEN])
        .expect("upload removed");

    let geometry = GrainGeometry {
        width,
        height,
        channels: 1,
        blocks_x: width / 4,
        blocks_y: height / 4,
        step: 4,
        ring_frames: 1,
    };
    let frame = GrainFrame {
        input: &input_buf,
        output: &out_buf,
        frame_slot: 0,
        next_or_own_slot: 0,
        has_source: false,
    };
    let plan = RemovedPlan {
        channel: 0,
        luma_binned: true,
    };
    let buffers = RemovedBuffers {
        partials: &partials_buf,
        removed: &removed_buf,
    };

    run_grain_removed_plan(&client, &geometry, &frame, &plan, &buffers, 0).expect("run removed");
    let reduced: Vec<f32> = client.read(&removed_buf).expect("read removed");

    for &(_, true_sigma, expected_bin) in &bands {
        let base = expected_bin * REMOVED_BIN_WORDS;
        let count = f64::from(reduced[base]);
        let sum = f64::from(reduced[base + 1]);
        let sum_sq = f64::from(reduced[base + 2]);
        assert!(
            count > 10_000.0,
            "bin {expected_bin} should capture band pixels, got {count}"
        );
        let var = ((sum_sq - sum * sum / count) / (count - 1.0)).max(0.0);
        let est_sigma = var.sqrt();
        let rel_err = (est_sigma - true_sigma).abs() / true_sigma;
        assert!(
            rel_err < 0.05,
            "bin {expected_bin}: est_sigma={est_sigma:.6} vs true={true_sigma:.6} (rel_err={rel_err:.4})"
        );
    }

    for bin in 0..REMOVED_BINS {
        if bands.iter().any(|&(_, _, expected)| expected == bin) {
            continue;
        }
        assert_eq!(
            reduced[bin * REMOVED_BIN_WORDS],
            0.0,
            "unpopulated bin {bin} must have 0 count"
        );
    }
}

#[test]
fn gpu_removed_measure_rejects_textured_clipped_and_overwrites_stale_partials() {
    let client = test_gpu_client();
    let width = 128_u32;
    let height = 96_u32;
    let pixels = (width * height) as usize;

    let grain = white_field(width as usize, height as usize, 4.0 / 255.0, 702);
    let smooth_input: Vec<f32> = grain.iter().map(|&g| (0.5 + g) as f32).collect();
    let smooth_out = vec![0.5_f32; pixels];

    let input_buf = client.upload(&smooth_input).expect("upload smooth input");
    let out_buf = client.upload(&smooth_out).expect("upload smooth out");
    let cells = cell_count(width, height) as usize;
    let partials_buf = client
        .alloc((cells * REMOVED_PARTIAL_LEN * size_of::<f32>()) as u64)
        .expect("alloc partials");
    let removed_buf = client
        .upload(&vec![0.0_f32; 2 * FRAME_REMOVED_LEN])
        .expect("upload removed");

    let geometry = GrainGeometry {
        width,
        height,
        channels: 1,
        blocks_x: width / 4,
        blocks_y: height / 4,
        step: 4,
        ring_frames: 1,
    };
    let plan = RemovedPlan {
        channel: 0,
        luma_binned: true,
    };
    let buffers = RemovedBuffers {
        partials: &partials_buf,
        removed: &removed_buf,
    };

    // Frame 0: accepted smooth cells populate `partials_buf` and reduce into slot 0.
    let frame0 = GrainFrame {
        input: &input_buf,
        output: &out_buf,
        frame_slot: 0,
        next_or_own_slot: 0,
        has_source: false,
    };
    run_grain_removed_plan(&client, &geometry, &frame0, &plan, &buffers, 0).expect("run frame 0");
    let after_frame0: Vec<f32> = client.read(&removed_buf).expect("read frame 0");
    let frame0_count: f32 = (0..REMOVED_BINS)
        .map(|bin| after_frame0[bin * REMOVED_BIN_WORDS])
        .sum();
    assert!(frame0_count > 0.0, "frame 0 should accept smooth cells");

    // Frame 1: top half has textured `out_t` (> FLAT_RANGE), bottom half has clipped `input`
    // (< CLIP_LOW or > CLIP_HIGH); reuses `partials_buf` without zeroing into slot 1.
    let mut bad_input = vec![0.5_f32; pixels];
    let mut bad_out = vec![0.5_f32; pixels];
    for py in 0..height {
        for px in 0..width {
            let idx = (py * width + px) as usize;
            if py < height / 2 {
                bad_out[idx] = if (px + py) % 2 == 0 { 0.4 } else { 0.6 };
            } else if px < width / 2 {
                bad_input[idx] = CLIP_LOW * 0.5;
            } else {
                bad_input[idx] = CLIP_HIGH + (1.0 - CLIP_HIGH) * 0.5;
            }
        }
    }
    let bad_input_buf = client.upload(&bad_input).expect("upload bad input");
    let bad_out_buf = client.upload(&bad_out).expect("upload bad out");
    let frame1 = GrainFrame {
        input: &bad_input_buf,
        output: &bad_out_buf,
        frame_slot: 0,
        next_or_own_slot: 0,
        has_source: false,
    };
    run_grain_removed_plan(&client, &geometry, &frame1, &plan, &buffers, 1).expect("run frame 1");
    let after_frame1: Vec<f32> = client.read(&removed_buf).expect("read frame 1");
    let frame1_slot = &after_frame1[FRAME_REMOVED_LEN..2 * FRAME_REMOVED_LEN];
    assert!(
        frame1_slot.iter().all(|&v| v == 0.0),
        "rejected frame 1 must overwrite all stale partials to 0.0"
    );
}

#[test]
fn gpu_removed_measure_pools_chroma_into_bin_zero() {
    let client = test_gpu_client();
    let width = 192_u32;
    let height = 128_u32;
    let pixels = (width * height) as usize;
    let true_sigma = 3.5 / 255.0;

    let noise = white_field(width as usize, height as usize, true_sigma, 703);
    let mut input = vec![0.0_f32; pixels * 2];
    let mut output = vec![0.0_f32; pixels * 2];

    for py in 0..height {
        let level = if py < height / 2 { 0.35_f32 } else { 0.65_f32 };
        for px in 0..width {
            let idx = (py * width + px) as usize;
            // Channel 0: dummy constant; Channel 1: measured chroma plane.
            output[idx * 2] = 0.5;
            input[idx * 2] = 0.5;
            output[idx * 2 + 1] = level;
            input[idx * 2 + 1] = level + noise[idx] as f32;
        }
    }

    let input_buf = client.upload(&input).expect("upload chroma input");
    let out_buf = client.upload(&output).expect("upload chroma out");
    let cells = cell_count(width, height) as usize;
    let partials_buf = client
        .alloc((cells * REMOVED_PARTIAL_LEN * size_of::<f32>()) as u64)
        .expect("alloc partials");
    let removed_buf = client
        .upload(&[0.0_f32; FRAME_REMOVED_LEN])
        .expect("upload removed");

    let geometry = GrainGeometry {
        width,
        height,
        channels: 2,
        blocks_x: width / 4,
        blocks_y: height / 4,
        step: 4,
        ring_frames: 1,
    };
    let frame = GrainFrame {
        input: &input_buf,
        output: &out_buf,
        frame_slot: 0,
        next_or_own_slot: 0,
        has_source: false,
    };
    let plan = RemovedPlan {
        channel: 1,
        luma_binned: false,
    };
    let buffers = RemovedBuffers {
        partials: &partials_buf,
        removed: &removed_buf,
    };

    run_grain_removed_plan(&client, &geometry, &frame, &plan, &buffers, 0).expect("run chroma removed");
    let reduced: Vec<f32> = client.read(&removed_buf).expect("read chroma removed");

    let count = f64::from(reduced[0]);
    let sum = f64::from(reduced[1]);
    let sum_sq = f64::from(reduced[2]);
    assert_eq!(
        count, pixels as f64,
        "all smooth chroma pixels should pool into bin 0"
    );
    let var = ((sum_sq - sum * sum / count) / (count - 1.0)).max(0.0);
    let est_sigma = var.sqrt();
    let rel_err = (est_sigma - true_sigma).abs() / true_sigma;
    assert!(
        rel_err < 0.05,
        "chroma bin 0: est_sigma={est_sigma:.6} vs true={true_sigma:.6} (rel_err={rel_err:.4})"
    );

    for bin in 1..REMOVED_BINS {
        let base = bin * REMOVED_BIN_WORDS;
        assert_eq!(reduced[base], 0.0, "chroma bin {bin} count must be 0");
        assert_eq!(reduced[base + 1], 0.0, "chroma bin {bin} sum must be 0");
        assert_eq!(reduced[base + 2], 0.0, "chroma bin {bin} sum_sq must be 0");
    }
}

#[test]
fn gpu_removed_measure_accepts_gentle_linear_ramp_and_rejects_steep_slope() {
    let client = test_gpu_client();
    let width = 64_u32;
    let height = 96_u32;
    let pixels = (width * height) as usize;
    let noise = white_field(width as usize, height as usize, 4.0 / 255.0, 750);
    let cells = cell_count(width, height) as usize;
    let partials_buf = client
        .alloc((cells * REMOVED_PARTIAL_LEN * size_of::<f32>()) as u64)
        .expect("alloc partials");
    let geometry = GrainGeometry {
        width,
        height,
        channels: 1,
        blocks_x: width / 4,
        blocks_y: height / 4,
        step: 4,
        ring_frames: 1,
    };
    let plan = RemovedPlan {
        channel: 0,
        luma_binned: true,
    };

    let run_slope = |slope_codes_per_px: f32| -> f32 {
        let mut out = vec![0.0_f32; pixels];
        let mut inp = vec![0.0_f32; pixels];
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                // Keep every cell inside (0.05, 0.95) so no column clamps flat.
                let base = 0.08 + (slope_codes_per_px / 255.0) * x as f32;
                out[idx] = base;
                inp[idx] = (base + noise[idx] as f32).clamp(0.05, 0.95);
            }
        }
        let input_buf = client.upload(&inp).expect("upload input");
        let out_buf = client.upload(&out).expect("upload out");
        let removed_buf = client
            .upload(&[0.0_f32; FRAME_REMOVED_LEN])
            .expect("upload removed");
        let frame = GrainFrame {
            input: &input_buf,
            output: &out_buf,
            frame_slot: 0,
            next_or_own_slot: 0,
            has_source: false,
        };
        let buffers = RemovedBuffers {
            partials: &partials_buf,
            removed: &removed_buf,
        };
        run_grain_removed_plan(&client, &geometry, &frame, &plan, &buffers, 0).expect("run removed");
        let reduced: Vec<f32> = client.read(&removed_buf).expect("read removed");
        (0..REMOVED_BINS)
            .map(|bin| reduced[bin * REMOVED_BIN_WORDS])
            .sum()
    };

    assert_eq!(
        run_slope(0.44),
        pixels as f32,
        "gentle 0.44 codes/px ramp must accept all cells"
    );
    assert_eq!(
        run_slope(2.0),
        0.0,
        "steep 2.0 codes/px slope must reject all cells"
    );
}

#[test]
fn gpu_removed_measure_excludes_tv_black_and_tv_white_cells() {
    let client = test_gpu_client();
    let width = 256_u32;
    let height = 192_u32;
    let band_h = 48_u32;
    let pixels = (width * height) as usize;
    let band_pixels = f64::from(width * band_h);

    let levels: [f32; 4] = [16.0 / 255.0, 24.0 / 255.0, 228.0 / 255.0, 235.0 / 255.0];
    let noise = white_field(width as usize, height as usize, 2.0 / 255.0, 760);
    let mut input = vec![0.0_f32; pixels];
    let mut output = vec![0.0_f32; pixels];

    for py in 0..height {
        let level = levels[(py / band_h) as usize];
        for px in 0..width {
            let idx = (py * width + px) as usize;
            let delta = (noise[idx] as f32).clamp(-8.0 / 255.0, 8.0 / 255.0);
            output[idx] = level;
            input[idx] = level + delta;
        }
    }

    let input_buf = client.upload(&input).expect("upload input");
    let out_buf = client.upload(&output).expect("upload out");
    let cells = cell_count(width, height) as usize;
    let partials_buf = client
        .alloc((cells * REMOVED_PARTIAL_LEN * size_of::<f32>()) as u64)
        .expect("alloc partials");
    let geometry = GrainGeometry {
        width,
        height,
        channels: 1,
        blocks_x: width / 4,
        blocks_y: height / 4,
        step: 4,
        ring_frames: 1,
    };
    let frame = GrainFrame {
        input: &input_buf,
        output: &out_buf,
        frame_slot: 0,
        next_or_own_slot: 0,
        has_source: false,
    };

    let luma_removed_buf = client
        .upload(&[0.0_f32; FRAME_REMOVED_LEN])
        .expect("upload luma removed");
    let luma_plan = RemovedPlan {
        channel: 0,
        luma_binned: true,
    };
    let luma_buffers = RemovedBuffers {
        partials: &partials_buf,
        removed: &luma_removed_buf,
    };
    run_grain_removed_plan(&client, &geometry, &frame, &luma_plan, &luma_buffers, 0)
        .expect("run luma removed");
    let luma_reduced: Vec<f32> = client.read(&luma_removed_buf).expect("read luma removed");

    assert_eq!(
        f64::from(luma_reduced[REMOVED_BIN_WORDS]),
        band_pixels,
        "bin 1 must accept Y=24 band and exclude TV-black Y=16 band"
    );
    assert_eq!(
        f64::from(luma_reduced[14 * REMOVED_BIN_WORDS]),
        band_pixels,
        "bin 14 must accept Y=228 band and exclude TV-white Y=235 band"
    );

    let chroma_removed_buf = client
        .upload(&[0.0_f32; FRAME_REMOVED_LEN])
        .expect("upload chroma removed");
    let chroma_plan = RemovedPlan {
        channel: 0,
        luma_binned: false,
    };
    let chroma_buffers = RemovedBuffers {
        partials: &partials_buf,
        removed: &chroma_removed_buf,
    };
    run_grain_removed_plan(&client, &geometry, &frame, &chroma_plan, &chroma_buffers, 0)
        .expect("run chroma removed");
    let chroma_reduced: Vec<f32> = client.read(&chroma_removed_buf).expect("read chroma removed");

    assert_eq!(
        f64::from(chroma_reduced[0]),
        pixels as f64,
        "chroma mode must bypass luma in_band and pool all smooth bands into bin 0"
    );
}
