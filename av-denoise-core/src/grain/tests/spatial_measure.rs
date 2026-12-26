use crate::grain::consts::{
    AUTOCOV_LEN,
    GROUPED_AUTOCOV_LEN,
    GrainGeometry,
    LAG_COUNT,
    LAGS,
    MIN_AR_PIXELS,
    PARTIAL_LEN,
    SPATIAL_CELL,
    STRENGTH_GROUPS,
    spatial_cell_count,
};
use crate::grain::fit::{bucket_edges, undo_mean_removal, undo_plane_removal_16, yule_walker};
use crate::grain::kernels::{GrainFrame, SpatialTableBuffers, TablePlan, run_grain_spatial_measure_plan};
use crate::grain::tests::synthetic::ar_field;
use crate::testing::test_gpu_client;

/// Simulates exact `16x16` plane-detrended 46-lag autocovariance on a `width x height` field.
fn simulate_plane_detrended_16(field: &[f64], width: usize, height: usize) -> Vec<f64> {
    let mut record = vec![0.0_f64; LAG_COUNT + 1];
    let cells_x = width / 16;
    let cells_y = height / 16;

    for cy in 0..cells_y {
        let oy = cy * 16;
        if oy + 16 + 3 > height {
            continue;
        }

        for cx in 0..cells_x {
            let ox = cx * 16;
            if ox < 6 || ox + 16 + 6 > width {
                continue;
            }

            let mut sum_val = 0.0;
            let mut sum_u = 0.0;
            let mut sum_v = 0.0;
            for y in 0..16 {
                let v = y as f64 - 7.5;
                for x in 0..16 {
                    let u = x as f64 - 7.5;
                    let val = field[(oy + y) * width + (ox + x)];
                    sum_val += val;
                    sum_u += u * val;
                    sum_v += v * val;
                }
            }

            let a = sum_val / 256.0;
            let b = sum_u / 5440.0;
            let c = sum_v / 5440.0;

            let detrended = |lx: i32, ly: i32| -> f64 {
                let px = (ox as i32 + lx) as usize;
                let py = (oy as i32 + ly) as usize;
                let u = lx as f64 - 7.5;
                let v = ly as f64 - 7.5;
                field[py * width + px] - (a + b * u + c * v)
            };

            for (lane, &(dy, dx)) in LAGS.iter().enumerate() {
                let mut sum = 0.0;
                for y in 0..16_i32 {
                    for x in 0..16_i32 {
                        sum += detrended(x, y) * detrended(x + dx, y + dy);
                    }
                }
                record[lane] += sum;
            }
            record[LAG_COUNT] += 256.0;
        }
    }

    record
}

/// Generates a deterministic white-noise field with std `sigma`.
fn white_field(width: usize, height: usize, sigma: f64, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut next_u = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };

    let mut out = Vec::with_capacity(width * height);
    for _ in 0..(width * height) {
        let r = (-2.0 * next_u().ln()).sqrt();
        let theta = std::f64::consts::TAU * next_u();
        out.push(sigma * r * theta.cos());
    }

    out
}

#[test]
fn undo_plane_removal_16_recovers_white_noise_exactly() {
    let field = white_field(512, 512, 4.0 / 255.0, 901);
    let record = simulate_plane_detrended_16(&field, 512, 512);
    let corrected = undo_plane_removal_16(&record);

    let r0 = corrected[0];
    assert!(r0 > 0.0);
    for (lane, &val) in corrected[1..LAG_COUNT].iter().enumerate() {
        let rho = val / r0;
        assert!(
            rho.abs() < 0.015,
            "white noise lag {lane} ({:?}): corrected rho = {rho:.5}",
            LAGS[lane + 1]
        );
    }
}

#[test]
fn undo_plane_removal_16_recovers_coarse_ar_correlations() {
    let mut true_weights = [0.0_f64; 24];
    // Strong lag-1 horizontal (index 23: dy=0, dx=-1) and vertical (index 20: dy=-1, dx=0).
    true_weights[23] = 0.55;
    true_weights[20] = 0.30;
    true_weights[19] = -0.15;

    let width = 512usize;
    let height = 512usize;
    let raw_grain = ar_field(&true_weights, width, height, 902);
    let scale = 6.0 / 255.0;
    // Add a linear shading ramp that plane-detrending must cancel completely.
    let mut ramped = vec![0.0_f64; width * height];
    for y in 0..height {
        for x in 0..width {
            ramped[y * width + x] = 0.5 + (0.08 / 255.0) * x as f64 - (0.06 / 255.0) * y as f64
                + scale * raw_grain[y * width + x];
        }
    }

    let record_16 = simulate_plane_detrended_16(&ramped, width, height);
    let corrected_16 = undo_plane_removal_16(&record_16);
    let solved = yule_walker(&corrected_16).expect("yule_walker succeeds");

    for (idx, (&got, &want)) in solved.iter().zip(&true_weights).enumerate() {
        assert!(
            (got - want).abs() < 0.03,
            "AR coeff {idx}: got {got:.4}, expected {want:.4}"
        );
    }

    // Raw lag bias on 16x16 plane removal is smaller than 8x8 mean removal on coarse grain.
    let raw_lag1_16 = record_16[1] / record_16[0];
    let corr_lag1_16 = corrected_16[1] / corrected_16[0];
    let bias_16 = (corr_lag1_16 - raw_lag1_16).abs();
    let fake_8x8_bias =
        (undo_mean_removal(&record_16)[1] / undo_mean_removal(&record_16)[0] - raw_lag1_16).abs();
    assert!(
        bias_16 < fake_8x8_bias,
        "16x16 bias {bias_16:.5} should be smaller than 8x8 bias {fake_8x8_bias:.5}"
    );
}

#[test]
fn gpu_spatial_measure_removes_linear_gradient_and_works_on_still_frames() {
    let client = test_gpu_client();
    let width = 320_u32;
    let height = 256_u32;
    let mut true_weights = [0.0_f64; 24];
    true_weights[23] = 0.50;
    true_weights[20] = 0.25;

    let raw_grain = ar_field(&true_weights, width as usize, height as usize, 903);
    let scale = 5.0 / 255.0;
    let mut input = vec![0.0_f32; (width * height) as usize];
    let mut out_t = vec![0.0_f32; (width * height) as usize];
    for y in 0..height as usize {
        for x in 0..width as usize {
            // Smooth linear shading ramp: 28x19 span is < FLAT_RANGE (5/255).
            let base = 0.5 + (0.04 / 255.0) * x as f64 - (0.03 / 255.0) * y as f64;
            let idx = y * width as usize + x;
            out_t[idx] = base as f32;
            input[idx] = (base + scale * raw_grain[idx]) as f32;
        }
    }

    let input_buf = client.upload(&input).expect("upload input");
    let out_buf = client.upload(&out_t).expect("upload out_t");
    let edges = bucket_edges();
    let edges_buf = client.upload(&edges).expect("upload edges");
    let cells = spatial_cell_count(width, height) as usize;
    let partials_buf = client
        .upload(&vec![999.0_f32; cells * PARTIAL_LEN])
        .expect("upload partials");
    let autocov_buf = client
        .upload(&vec![0.0_f32; GROUPED_AUTOCOV_LEN])
        .expect("upload autocov");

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
    let plan = TablePlan {
        channel: 0,
        luma_band: true,
        sigma_hint: 0.0,
    };
    let buffers = SpatialTableBuffers {
        edges: &edges_buf,
        partials: &partials_buf,
        autocov: &autocov_buf,
    };

    run_grain_spatial_measure_plan(&client, &geometry, &frame, &plan, &buffers, 0)
        .expect("run spatial measure plan");

    let reduced: Vec<f32> = client.read(&autocov_buf).expect("read autocov");
    let mut total_pixels = 0.0_f64;
    let mut pooled = vec![0.0_f64; LAG_COUNT + 1];
    for group in 0..STRENGTH_GROUPS {
        let base = group * AUTOCOV_LEN;
        let px = f64::from(reduced[base + LAG_COUNT]);
        total_pixels += px;
        for lane in 0..LAG_COUNT {
            pooled[lane] += f64::from(reduced[base + lane]);
        }
        pooled[LAG_COUNT] += px;
    }

    assert!(
        total_pixels > MIN_AR_PIXELS,
        "expected > {MIN_AR_PIXELS} pixels on smooth still frame, got {total_pixels}"
    );
    let corrected = undo_plane_removal_16(&pooled);
    let solved = yule_walker(&corrected).expect("solve AR from GPU spatial autocov");
    assert!(
        (solved[23] - true_weights[23]).abs() < 0.08 && (solved[20] - true_weights[20]).abs() < 0.08,
        "GPU spatial AR solved {:?} vs true ({}, {})",
        (solved[23], solved[20]),
        true_weights[23],
        true_weights[20]
    );
}

#[test]
fn gpu_spatial_measure_handles_non_multiple_of_16_height_and_overwrites_stale_partials() {
    let client = test_gpu_client();
    let width = 256_u32;
    let height = 136_u32;
    assert_eq!(height % SPATIAL_CELL, 8);
    assert_eq!(spatial_cell_count(width, height), 16 * 8);

    let pixels = (width * height) as usize;
    let grain = white_field(width as usize, height as usize, 4.0 / 255.0, 904);
    let smooth_input: Vec<f32> = grain.iter().map(|&g| (0.5 + g) as f32).collect();
    let smooth_out = vec![0.5_f32; pixels];

    let input_buf = client.upload(&smooth_input).expect("upload smooth input");
    let out_buf = client.upload(&smooth_out).expect("upload smooth out");
    let edges = bucket_edges();
    let edges_buf = client.upload(&edges).expect("upload edges");
    let cells = spatial_cell_count(width, height) as usize;
    let partials_buf = client
        .alloc((cells * PARTIAL_LEN * size_of::<f32>()) as u64)
        .expect("alloc partials");
    let autocov_buf = client
        .upload(&vec![0.0_f32; 2 * GROUPED_AUTOCOV_LEN])
        .expect("upload autocov");

    let geometry = GrainGeometry {
        width,
        height,
        channels: 1,
        blocks_x: width / 4,
        blocks_y: height / 4,
        step: 4,
        ring_frames: 1,
    };
    let plan = TablePlan {
        channel: 0,
        luma_band: true,
        sigma_hint: 0.0,
    };
    let buffers = SpatialTableBuffers {
        edges: &edges_buf,
        partials: &partials_buf,
        autocov: &autocov_buf,
    };

    // Frame 0: accepted smooth cells populate `partials_buf` and reduce into slot 0.
    let frame0 = GrainFrame {
        input: &input_buf,
        output: &out_buf,
        frame_slot: 0,
        next_or_own_slot: 0,
        has_source: false,
    };
    run_grain_spatial_measure_plan(&client, &geometry, &frame0, &plan, &buffers, 0).expect("run frame 0");
    let after_frame0: Vec<f32> = client.read(&autocov_buf).expect("read frame 0");
    let frame0_pixels: f32 = (0..STRENGTH_GROUPS)
        .map(|g| after_frame0[g * AUTOCOV_LEN + LAG_COUNT])
        .sum();
    assert!(frame0_pixels > 0.0, "frame 0 should accept smooth interior cells");

    // Frame 1: textured out_t (checkerboard > FLAT_RANGE) reuses the exact same `partials_buf`
    // without zeroing and reduces into fresh slot 1; every cell must overwrite its partial to 0.0.
    let textured_out: Vec<f32> = (0..pixels).map(|i| if i % 2 == 0 { 0.4 } else { 0.6 }).collect();
    let textured_buf = client.upload(&textured_out).expect("upload textured out");
    let frame1 = GrainFrame {
        input: &input_buf,
        output: &textured_buf,
        frame_slot: 0,
        next_or_own_slot: 0,
        has_source: false,
    };
    run_grain_spatial_measure_plan(&client, &geometry, &frame1, &plan, &buffers, 1).expect("run frame 1");
    let after_frame1: Vec<f32> = client.read(&autocov_buf).expect("read frame 1");
    let frame1_slot = &after_frame1[GROUPED_AUTOCOV_LEN..2 * GROUPED_AUTOCOV_LEN];
    assert!(
        frame1_slot.iter().all(|&v| v == 0.0),
        "rejected frame 1 must overwrite all stale partials to 0.0"
    );
}

#[test]
fn gpu_spatial_measure_accepts_wide_ramp_and_static_frozen_residual_with_sigma_hint() {
    let client = test_gpu_client();
    let width = 256_u32;
    let height = 144_u32;
    let pixels = (width * height) as usize;
    let sigma = 12.0 / 255.0_f64;
    let grain = white_field(width as usize, height as usize, sigma, 910);

    let edges = bucket_edges();
    let edges_buf = client.upload(&edges).expect("upload edges");
    let cells = spatial_cell_count(width, height) as usize;
    let partials_buf = client
        .alloc((cells * PARTIAL_LEN * size_of::<f32>()) as u64)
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

    let run_case = |input: &[f32], out: &[f32], sigma_hint: f32| -> f32 {
        let input_buf = client.upload(input).expect("upload input");
        let out_buf = client.upload(out).expect("upload out");
        let autocov_buf = client
            .upload(&vec![0.0_f32; GROUPED_AUTOCOV_LEN])
            .expect("upload autocov");
        let frame = GrainFrame {
            input: &input_buf,
            output: &out_buf,
            frame_slot: 0,
            next_or_own_slot: 0,
            has_source: false,
        };
        let plan = TablePlan {
            channel: 0,
            luma_band: true,
            sigma_hint,
        };
        let buffers = SpatialTableBuffers {
            edges: &edges_buf,
            partials: &partials_buf,
            autocov: &autocov_buf,
        };
        run_grain_spatial_measure_plan(&client, &geometry, &frame, &plan, &buffers, 0)
            .expect("run spatial measure");
        let reduced: Vec<f32> = client.read(&autocov_buf).expect("read autocov");
        (0..STRENGTH_GROUPS)
            .map(|g| reduced[g * AUTOCOV_LEN + LAG_COUNT])
            .sum()
    };

    // Case 1: WideRamp (0.44 codes/px) with clean denoised ramp passes even with sigma_hint = 0.0.
    let mut ramp_out = vec![0.0_f32; pixels];
    let mut ramp_in = vec![0.0_f32; pixels];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            let base = 0.25 + (0.44 / 255.0) * x as f32;
            ramp_out[idx] = base;
            ramp_in[idx] = (base + grain[idx] as f32).clamp(0.05, 0.95);
        }
    }
    assert!(
        run_case(&ramp_in, &ramp_out, 0.0) > 0.0,
        "WideRamp should accept cells after plane detrending"
    );

    // Case 2: StaticFrozen (out_t == input) accepts cells when sigma_hint = sigma.
    assert!(
        run_case(&ramp_in, &ramp_in, sigma as f32) > 0.0,
        "StaticFrozen (out_t == input) should accept cells with sigma_hint"
    );

    // Case 3: 12/255 cel step edge across every cell must reject.
    let mut step_out = vec![0.0_f32; pixels];
    let mut step_in = vec![0.0_f32; pixels];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            let base = if (x % 16) < 8 { 0.45 } else { 0.45 + 12.0 / 255.0 };
            step_out[idx] = base;
            step_in[idx] = (base + grain[idx] as f32).clamp(0.05, 0.95);
        }
    }
    assert_eq!(
        run_case(&step_in, &step_out, sigma as f32),
        0.0,
        "12/255 cel step edge must be rejected even with sigma_hint"
    );

    // Case 4: 4x4 sub-block checkerboard (amplitude 30/255) must reject via subblock_range guard.
    let mut checker_out = vec![0.0_f32; pixels];
    let mut checker_in = vec![0.0_f32; pixels];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            let sign = if ((x / 4) + (y / 4)).is_multiple_of(2) {
                1.0_f32
            } else {
                -1.0_f32
            };
            let base = 0.5 + sign * (30.0 / 255.0);
            checker_out[idx] = base;
            checker_in[idx] = (base + grain[idx] as f32).clamp(0.05, 0.95);
        }
    }
    assert_eq!(
        run_case(&checker_in, &checker_out, sigma as f32),
        0.0,
        "4x4 sub-block checkerboard must be rejected"
    );
}
