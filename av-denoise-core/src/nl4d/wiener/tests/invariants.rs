use super::reference::{DCT8_BASIS, SPATIAL_SCALE_8, dct2d_fwd_8x8, dct2d_inv_8x8, run_gpu_wiener};
use crate::engine::align::StorageAlign;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::wiener::WienerStrength;
use crate::nl4d::wiener::kernels::WienerGeometry;
use crate::testing::test_gpu_client;

fn make_geom(width: u32, height: u32, channels: u32, radius: u32, align: StorageAlign) -> WienerGeometry {
    let grid = fine_motion_ctx(width, height, radius, align);
    WienerGeometry {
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

#[test]
fn temporal_dc_invariance_static_integer_and_subpixel_panning_hair() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 32_u32;
    let height = 32_u32;
    let radius = 2_u32;
    let geom = make_geom(width, height, 1, radius, align);
    let frame_elems = (width * height) as usize;
    let base_val = 0.25_f32;
    let hair_amp = 110.0 / 255.0;

    // 1. Static 1-px vertical hair: exact 0-ULP passthrough.
    let mut static_frame = vec![base_val; frame_elems];
    for py in 0..height as usize {
        static_frame[py * width as usize + 16] = base_val + hair_amp;
    }
    let static_ring: Vec<f32> = (0..5).flat_map(|_| static_frame.iter().copied()).collect();
    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let high_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let slots = vec![0_u32, 1, 3, 4];

    let static_out = run_gpu_wiener(
        &client,
        &geom,
        WienerStrength::VERY_HIGH.preset(),
        2,
        &static_ring,
        &zero_mv,
        &high_conf,
        &slots,
    );
    for (idx, (&got, &want)) in static_out.output.iter().zip(static_frame.iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "static hair pixel {idx} must be 0-ULP"
        );
    }

    // 2. Integer-panning (+1 px/frame) 1-px vertical hair with exact MVs: 0-ULP passthrough.
    let mut pan_ring = vec![base_val; 5 * frame_elems];
    for slot in 0..5_usize {
        let hair_x = 14 + slot;
        for py in 0..height as usize {
            pan_ring[slot * frame_elems + py * width as usize + hair_x] = base_val + hair_amp;
        }
    }
    let mut pan_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let shifts = [-2.0_f32, -1.0, 1.0, 2.0];
    let blocks = (geom.blocks_x * geom.blocks_y) as usize;
    for (nb_k, &dx) in shifts.iter().enumerate() {
        for blk in 0..blocks {
            pan_mv[nb_k * geom.mv_stride as usize + blk * 2] = dx;
        }
    }

    let pan_out = run_gpu_wiener(
        &client,
        &geom,
        WienerStrength::VERY_HIGH.preset(),
        2,
        &pan_ring,
        &pan_mv,
        &high_conf,
        &slots,
    );
    let centre_pan = &pan_ring[2 * frame_elems..3 * frame_elems];
    for (idx, (&got, &want)) in pan_out.output.iter().zip(centre_pan.iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "integer-panning hair pixel {idx} must be 0-ULP"
        );
    }

    // 3. Sub-pixel panning (+0.5 px/frame) 1-px hair at HIGH retains >= 90% contrast.
    let mut sub_ring = vec![base_val; 5 * frame_elems];
    for slot in 0..5_usize {
        let center = 15.0 + 0.5 * slot as f32;
        for py in 0..height as usize {
            for px in 0..width as usize {
                let dist = (px as f32 - center).abs();
                if dist < 1.0 {
                    sub_ring[slot * frame_elems + py * width as usize + px] =
                        base_val + hair_amp * (1.0 - dist);
                }
            }
        }
    }
    let mut sub_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let sub_shifts = [-1.0_f32, -0.5, 0.5, 1.0];
    for (nb_k, &dx) in sub_shifts.iter().enumerate() {
        for blk in 0..blocks {
            sub_mv[nb_k * geom.mv_stride as usize + blk * 2] = dx;
        }
    }

    let sub_out = run_gpu_wiener(
        &client,
        &geom,
        WienerStrength::HIGH.preset(),
        2,
        &sub_ring,
        &sub_mv,
        &high_conf,
        &slots,
    );
    let peak_got = sub_out.output[16 * width as usize + 16] - base_val;
    let retention = peak_got / hair_amp;
    assert!(
        retention >= 0.90,
        "sub-pixel panning 1-px hair must retain >= 90% contrast at HIGH, got {:.4}",
        retention
    );
}

#[test]
fn strict_contractiveness_and_zero_r8_dilution() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 24_u32;
    let height = 24_u32;
    let preset = WienerStrength::VERY_HIGH.preset();
    let base = 0.50_f32;
    let spike = 0.5 * preset.th_gate;
    let frame_elems = (width * height) as usize;

    // Unequal tapers via [0, 1, 1, 0] and partial taper offsets: never amplify a centre spike.
    let geom2 = make_geom(width, height, 1, 2, align);
    let zero_mv2 = vec![0.0_f32; (geom2.neighbours * geom2.mv_stride) as usize];
    let high_conf2 = vec![1.0_f32; (geom2.neighbours * geom2.conf_stride) as usize];
    let slots2 = vec![0_u32, 1, 3, 4];

    for outer_offset in [preset.th_gate * 2.0, preset.th_gate * 0.90] {
        let mut ring = vec![base; 5 * frame_elems];
        ring[2 * frame_elems..3 * frame_elems].fill(base + spike);
        ring[0..frame_elems].fill(base + spike + outer_offset);
        ring[4 * frame_elems..5 * frame_elems].fill(base + spike + outer_offset);

        let gpu = run_gpu_wiener(&client, &geom2, preset, 2, &ring, &zero_mv2, &high_conf2, &slots2);
        let centre_val = gpu.output[12 * width as usize + 12];
        assert!(
            (centre_val - base).abs() <= spike + 1.0e-6,
            "strict contractiveness violated: |{centre_val} - {base}| > {spike}"
        );
    }

    // Zero R=8 dilution: at R=8 with lags +/-2..+/-8 rejected (g=0) and t+/-1 at g=1,
    // suppression must match exact M=3 (2/3 of spike at ac_damp=1.0, w=0).
    let geom8 = make_geom(width, height, 1, 8, align);
    let zero_mv8 = vec![0.0_f32; (geom8.neighbours * geom8.mv_stride) as usize];
    let high_conf8 = vec![1.0_f32; (geom8.neighbours * geom8.conf_stride) as usize];
    let mut slots8 = Vec::with_capacity(16);
    for slot in 0..17_u32 {
        if slot != 8 {
            slots8.push(slot);
        }
    }

    let mut ring8 = vec![base + 5.0 * preset.th_gate; 17 * frame_elems];
    ring8[8 * frame_elems..9 * frame_elems].fill(base + spike);
    // Immediate neighbours t-1 (slot 7) and t+1 (slot 9) hold pure `base`, so diff = -spike -> g ~ 1.
    // Use tiny spike so g_n = 1 - (spike/th_gate)^4 ~ 1.0 and Wiener w == 0.0.
    let tiny_spike = 0.05 * preset.th_gate;
    ring8[8 * frame_elems..9 * frame_elems].fill(base + tiny_spike);
    ring8[7 * frame_elems..8 * frame_elems].fill(base);
    ring8[9 * frame_elems..10 * frame_elems].fill(base);

    let gpu8 = run_gpu_wiener(
        &client,
        &geom8,
        preset,
        8,
        &ring8,
        &zero_mv8,
        &high_conf8,
        &slots8,
    );
    let got_delta = gpu8.output[12 * width as usize + 12] - (base + tiny_spike);
    let ratio = (tiny_spike / preset.th_gate).powi(2);
    let g_exact = 1.0 - ratio * ratio;
    let want_delta = -(2.0 * g_exact / (1.0 + 2.0 * g_exact)) * tiny_spike * preset.ac_damp;
    assert!(
        (got_delta - want_delta).abs() < 1.0e-5,
        "R=8 zero dilution: got delta {got_delta}, want {want_delta}"
    );
}

#[test]
fn continuous_quartic_taper_decays_monotonically_to_zero_at_th_gate() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 16_u32;
    let height = 16_u32;
    let geom = make_geom(width, height, 1, 1, align);
    let preset = WienerStrength::MEDIUM.preset();
    let frame_elems = (width * height) as usize;
    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let high_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let slots = vec![0_u32, 2];
    let base = 0.40_f32;

    let scales = [0.95_f32, 0.97, 0.99, 0.995, 1.00, 1.02, 1.05];
    let mut prev_delta = f32::INFINITY;

    for &scale in &scales {
        let offset = scale * preset.th_gate;
        let mut ring = vec![base + offset; 3 * frame_elems];
        ring[frame_elems..2 * frame_elems].fill(base);

        let gpu = run_gpu_wiener(&client, &geom, preset, 1, &ring, &zero_mv, &high_conf, &slots);
        let delta = (gpu.output[8 * width as usize + 8] - base).abs();

        assert!(
            delta <= prev_delta + 1.0e-7,
            "taper must decay monotonically: scale={scale} delta={delta} > prev={prev_delta}"
        );
        if scale >= 1.0 {
            assert_eq!(
                gpu.output[8 * width as usize + 8].to_bits(),
                base.to_bits(),
                "scale={scale} >= 1.0 must be exact 0.0 delta"
            );
        } else {
            assert!(delta > 0.0, "scale={scale} < 1.0 must produce positive delta");
        }

        prev_delta = delta;
    }
}

#[test]
fn frequency_selectivity_suppresses_low_freq_blotch_while_retaining_high_freq_detail() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 16_u32;
    let height = 16_u32;
    let geom = make_geom(width, height, 1, 2, align);
    let preset = WienerStrength::VERY_HIGH.preset();
    let frame_elems = (width * height) as usize;
    let base = 0.50_f32;

    // Construct an 8x8 DCT residual with simultaneous (1,1) blotch and (7,7) high-freq signal
    // placed in the block covering pixels [2..10, 2..10] (block bx=1, by=1 -> origin (2, 2)).
    let a_11 = 2.5 * preset.th_gate;
    let a_77 = 4.5 * preset.th_gate;
    let mut coeffs = [0.0_f32; 64];
    coeffs[8 + 1] = a_11;
    coeffs[7 * 8 + 7] = a_77;
    let spatial = dct2d_inv_8x8(&coeffs);

    // Tile periodically across the 16x16 plane so all covering blocks share the same signal.
    let mut centre = vec![base; frame_elems];
    for py in 0..height as usize {
        for px in 0..width as usize {
            let local_u = (px + 6) % 8;
            let local_v = (py + 6) % 8;
            centre[py * width as usize + px] = base - spatial[local_v * 8 + local_u];
        }
    }

    // All 4 neighbours hold `base`, so diff = +spatial for every neighbour.
    // Check MSE of spatial: (a_11^2 + a_77^2) / 64 = (6.25 + 20.25)/64 * th_gate^2 = 0.414 * th_gate^2 < th_gate^2!
    let mut ring = vec![base; 5 * frame_elems];
    ring[2 * frame_elems..3 * frame_elems].copy_from_slice(&centre);

    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let high_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let slots = vec![0_u32, 1, 3, 4];

    let gpu = run_gpu_wiener(&client, &geom, preset, 2, &ring, &zero_mv, &high_conf, &slots);

    // Extract block (bx=1, by=1) filtered delta and project onto DCT basis (1,1) and (7,7).
    let block_idx = (geom.blocks_x + 1) as usize;
    let mut blk_delta = [0.0_f32; 64];
    blk_delta.copy_from_slice(&gpu.filtered_blocks[block_idx * 64..(block_idx + 1) * 64]);
    let delta_dct = dct2d_fwd_8x8(&blk_delta);

    let mse = (a_11 * a_11 + a_77 * a_77) / 64.0;
    let ratio = mse / (preset.th_gate * preset.th_gate);
    let g_k = 1.0 - ratio * ratio;
    let g_sum = 4.0 * g_k;
    let inv_w = 1.0 / (1.0 + g_sum);
    let d_bar_11 = (4.0 * g_k * a_11) * inv_w;
    let d_bar_77 = (4.0 * g_k * a_77) * inv_w;

    // Verify (1,1) has w == 0.0 (alpha == ac_damp == 1.0 -> full suppression of d_bar_11).
    let var_scale = (g_sum * g_sum + 4.0 * g_k * g_k) * inv_w * inv_w;
    let sig_11 = preset.sigma_ac * SPATIAL_SCALE_8[1] * SPATIAL_SCALE_8[1];
    assert!(
        d_bar_11 * d_bar_11 <= var_scale * sig_11 * sig_11,
        "test setup expects (1,1) blotch energy <= sig_sq"
    );
    assert!(
        (delta_dct[8 + 1] - preset.ac_damp * d_bar_11).abs() < 1.0e-5,
        "(1,1) blotch must be suppressed with w=0: got {}, want {}",
        delta_dct[8 + 1],
        preset.ac_damp * d_bar_11
    );

    // Verify (7,7) retains > 85% (w > 0.85 -> |delta_dct[7,7] / d_bar_77| < 0.15).
    let w_77 = 1.0 - (delta_dct[7 * 8 + 7] / (preset.ac_damp * d_bar_77));
    assert!(
        w_77 > 0.85,
        "(7,7) high-freq detail must retain w > 0.85, got {w_77}"
    );
}

#[test]
fn noisy_symmetric_linear_fade_has_zero_mean_lag_and_reduces_noise_variance() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_geom(width, height, 1, 2, align);
    let preset = WienerStrength::HIGH.preset();
    let frame_elems = (width * height) as usize;
    let zero_mv = vec![0.0_f32; (geom.neighbours * geom.mv_stride) as usize];
    let high_conf = vec![1.0_f32; (geom.neighbours * geom.conf_stride) as usize];
    let slots = vec![0_u32, 1, 3, 4];

    // Symmetric linear fade +/- 2.5/255 per step around 0.50 with 0.8/255 checkerboard noise on centre.
    let fade_step = 2.5 / 255.0;
    let noise_amp = 0.8 / 255.0;
    let mut ring = vec![0.0_f32; 5 * frame_elems];
    let lags = [-2.0_f32, -1.0, 0.0, 1.0, 2.0];

    for (slot, &lag) in lags.iter().enumerate() {
        let base = 0.50 + lag * fade_step;
        let base_off = slot * frame_elems;
        for py in 0..height as usize {
            for px in 0..width as usize {
                let sign = if (px + py) % 2 == 0 { 1.0_f32 } else { -1.0 };
                let noise = if slot == 2 { noise_amp * sign } else { 0.0 };
                ring[base_off + py * width as usize + px] = base + noise;
            }
        }
    }

    let gpu = run_gpu_wiener(&client, &geom, preset, 2, &ring, &zero_mv, &high_conf, &slots);

    // Measure interior region [4..28, 4..28].
    let mut sum = 0.0_f64;
    let mut count = 0_usize;
    for py in 4..28_usize {
        for px in 4..28_usize {
            sum += f64::from(gpu.output[py * width as usize + px]);
            count += 1;
        }
    }
    let mean = (sum / count as f64) as f32;
    assert!(
        (mean - 0.50).abs() < 1.0e-5,
        "symmetric linear fade mean lag must be < 1e-5, got mean={mean}"
    );

    let mut out_var_sum = 0.0_f64;
    for py in 4..28_usize {
        for px in 4..28_usize {
            let diff = f64::from(gpu.output[py * width as usize + px] - mean);
            out_var_sum += diff * diff;
        }
    }
    let out_var = out_var_sum / count as f64;
    let in_var = f64::from(noise_amp) * f64::from(noise_amp);
    assert!(
        out_var / in_var < 0.60,
        "noise variance ratio must be < 0.60, got {:.4}",
        out_var / in_var
    );
}

#[test]
fn cut_occlusion_nan_oob_hair_and_wake_safety_yield_bit_exact_passthrough() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 32_u32;
    let height = 32_u32;
    let geom = make_geom(width, height, 1, 1, align);
    let preset = WienerStrength::VERY_HIGH.preset();
    let frame_elems = (width * height) as usize;
    let slots = vec![0_u32, 2];
    let blocks = (geom.blocks_x * geom.blocks_y) as usize;
    let base = 0.30_f32;

    // 1. Confidence in {-1.0, -0.99, NaN} must reject bit-exactly.
    for bad_conf in [-1.0_f32, -0.99, f32::NAN] {
        let mut ring = vec![base + 0.005; 3 * frame_elems];
        ring[frame_elems..2 * frame_elems].fill(base);
        let mv = vec![0.0_f32; (2 * geom.mv_stride) as usize];
        let conf = vec![bad_conf; (2 * geom.conf_stride) as usize];

        let gpu = run_gpu_wiener(&client, &geom, preset, 1, &ring, &mv, &conf, &slots);
        assert!(
            gpu.output.iter().all(|&val| val.to_bits() == base.to_bits()),
            "conf={bad_conf} must yield bit-exact passthrough"
        );
    }

    // 2. OOB / Inf / NaN MVs must reject bit-exactly.
    for bad_mv in [1000.0_f32, -1000.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut ring = vec![base + 0.005; 3 * frame_elems];
        ring[frame_elems..2 * frame_elems].fill(base);
        let mv = vec![bad_mv; (2 * geom.mv_stride) as usize];
        let conf = vec![1.0_f32; (2 * geom.conf_stride) as usize];

        let gpu = run_gpu_wiener(&client, &geom, preset, 1, &ring, &mv, &conf, &slots);
        assert!(
            gpu.output.iter().all(|&val| val.to_bits() == base.to_bits()),
            "mv={bad_mv} must yield bit-exact passthrough"
        );
    }

    // 3. Isolated 1-px +110/255 hair tip, 4-px partial-block moving hair, and 2-px wake
    // inside block (bx=4, by=4 -> origin (14, 14), pixels [14..22, 14..22]) must exceed th_gate
    // at VERY_HIGH (8.20/255) and yield exact 0.0 delta in that block.
    let zero_mv = vec![0.0_f32; (2 * geom.mv_stride) as usize];
    let high_conf = vec![1.0_f32; (2 * geom.conf_stride) as usize];
    let block_idx = (4 * geom.blocks_x + 4) as usize;

    type PatternPixel = (usize, usize, f32);
    let patterns: [(&str, &[PatternPixel]); 3] = [
        ("1-px hair tip", &[(17, 17, 110.0 / 255.0)]),
        (
            "4-px partial hair",
            &[
                (17, 14, 98.0 / 255.0),
                (17, 15, 102.0 / 255.0),
                (17, 16, 106.0 / 255.0),
                (17, 17, 110.0 / 255.0),
            ],
        ),
        ("2-px wake", &[(16, 17, 110.0 / 255.0), (17, 17, 110.0 / 255.0)]),
    ];

    for (name, pixels) in patterns {
        let mut ring = vec![base; 3 * frame_elems];
        for &(px, py, amp) in pixels {
            ring[frame_elems + py * width as usize + px] = base + amp;
        }

        let gpu = run_gpu_wiener(&client, &geom, preset, 1, &ring, &zero_mv, &high_conf, &slots);
        let blk_slice = &gpu.filtered_blocks[block_idx * 64..(block_idx + 1) * 64];
        assert!(
            blk_slice.iter().all(|&val| val.to_bits() == 0),
            "{name} must reject with g_k == 0.0 in block ({blocks} total blocks)"
        );
    }
}

#[test]
fn chroma_coupling_rejects_both_lanes_preserves_hue_and_is_swap_symmetric() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let width = 24_u32;
    let height = 24_u32;
    let geom = make_geom(width, height, 2, 1, align);
    let preset = WienerStrength::VERY_HIGH.preset();
    let frame_elems = (width * height * 2) as usize;
    let zero_mv = vec![0.0_f32; (2 * geom.mv_stride) as usize];
    let high_conf = vec![1.0_f32; (2 * geom.conf_stride) as usize];
    let slots = vec![0_u32, 2];

    // 1. Single-lane Cr mismatch (+25/255) rejects BOTH Cb and Cr bit-exactly via fmax(mse_cb, mse_cr).
    let mut ring = vec![0.50_f32; 3 * frame_elems];
    for idx in 0..(width * height) as usize {
        // Centre has small Cb perturbation (+2/255) that would normally be filtered,
        // while neighbours have a large Cr mismatch (+25/255) that triggers the gate.
        ring[frame_elems + idx * 2] = 0.50 + 2.0 / 255.0;
        ring[idx * 2 + 1] = 0.50 + 25.0 / 255.0;
        ring[2 * frame_elems + idx * 2 + 1] = 0.50 + 25.0 / 255.0;
    }

    let rej_gpu = run_gpu_wiener(&client, &geom, preset, 1, &ring, &zero_mv, &high_conf, &slots);
    let centre_slice = &ring[frame_elems..2 * frame_elems];
    for (idx, (&got, &want)) in rej_gpu.output.iter().zip(centre_slice.iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "single-lane Cr mismatch must reject both lanes bit-exactly at idx={idx}"
        );
    }

    // 2. Joint chroma Wiener preserves exact hue ratio and is swap-symmetric under (Cb <-> Cr).
    let mut hue_ring = vec![0.50_f32; 3 * frame_elems];
    let cb_amp = 2.5 / 255.0;
    let cr_amp = 1.0 / 255.0;
    for py in 0..height as usize {
        for px in 0..width as usize {
            // Use DCT (7,7) checkerboard so energy > sig_sq and Wiener gain is strictly in (0, 1).
            let basis = DCT8_BASIS[7 * 8 + (px % 8)] * DCT8_BASIS[7 * 8 + (py % 8)];
            let idx = (py * width as usize + px) * 2;
            hue_ring[frame_elems + idx] = 0.50 + cb_amp * basis * 8.0;
            hue_ring[frame_elems + idx + 1] = 0.50 + cr_amp * basis * 8.0;
        }
    }

    let mut swapped_ring = vec![0.0_f32; 3 * frame_elems];
    for pair in 0..(3 * width * height) as usize {
        swapped_ring[pair * 2] = hue_ring[pair * 2 + 1];
        swapped_ring[pair * 2 + 1] = hue_ring[pair * 2];
    }

    let out_orig = run_gpu_wiener(&client, &geom, preset, 1, &hue_ring, &zero_mv, &high_conf, &slots);
    let out_swap = run_gpu_wiener(
        &client,
        &geom,
        preset,
        1,
        &swapped_ring,
        &zero_mv,
        &high_conf,
        &slots,
    );

    let want_ratio = cb_amp / cr_amp;
    for py in 4..20_usize {
        for px in 4..20_usize {
            let idx = (py * width as usize + px) * 2;
            let d_cb = out_orig.output[idx] - 0.50;
            let d_cr = out_orig.output[idx + 1] - 0.50;
            if d_cr.abs() > 1.0e-4 {
                let got_ratio = d_cb / d_cr;
                assert!(
                    (got_ratio - want_ratio).abs() < 1.0e-3,
                    "chroma hue ratio must be preserved at ({px},{py}): got {got_ratio}, want {want_ratio}"
                );
            }

            assert!(
                (out_orig.output[idx] - out_swap.output[idx + 1]).abs() < 1.0e-6,
                "swap symmetry Cb->Cr failed at ({px},{py})"
            );
            assert!(
                (out_orig.output[idx + 1] - out_swap.output[idx]).abs() < 1.0e-6,
                "swap symmetry Cr->Cb failed at ({px},{py})"
            );
        }
    }
}
