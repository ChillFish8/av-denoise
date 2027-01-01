use super::{gaussian_noise, gently_shaded_wall, interior_median_conf};
use crate::motion::flow::constants::{PAIR_FLAG_CUT, PAIR_FLAG_REPEAT};
use crate::motion::flow::params::FlowParams;
use crate::motion::flow::run::FlowPass;
use crate::testing::test_gpu_client;

fn add_grain(base: &[f32], sigma: f32, seed: u32) -> Vec<f32> {
    if sigma == 0.0 {
        return base.to_vec();
    }

    let noise = gaussian_noise(base.len(), sigma, seed);
    base.iter()
        .zip(noise)
        .map(|(&pixel, sample)| (pixel + sample).clamp(0.0, 1.0))
        .collect()
}

fn measure_wall_pair(pass: &FlowPass, flow_fwd: &[f32], pair_frame: u64) -> (f32, f32) {
    let slot = pass.pair_slot(pair_frame).expect("pair slot") as usize;
    let flow_stride = pass.pair_ring().layout.flow_stride_words() as usize;
    let l1_w = pass.guide_layout().l1().width as usize;
    let l1_h = pass.guide_layout().l1().height as usize;
    let slice = &flow_fwd[slot * flow_stride..(slot + 1) * flow_stride];

    let mut mag_sum = 0.0_f32;
    let mut gt_half = 0_usize;
    let mut total = 0_usize;
    for row in 3..(l1_h - 3) {
        for col in 3..(l1_w - 3) {
            let block = row * l1_w + col;
            let vx = slice[block * 2];
            let vy = slice[block * 2 + 1];
            let mag = vx.hypot(vy);
            mag_sum += mag;
            if mag > 0.5 {
                gt_half += 1;
            }
            total += 1;
        }
    }

    (mag_sum / total as f32, gt_half as f32 / total as f32)
}

struct WallCase {
    label: &'static str,
    base: Vec<f32>,
    sigma: f32,
    max_mean_mag: f32,
    max_gt_half: f32,
    seed_base: u32,
}

#[test]
fn flow_pass_suppresses_moderate_grain_flat_and_shaded_wall_wandering() {
    let client = test_gpu_client();
    let (width, height) = (256_u32, 192_u32);
    let sigma = 3.5 / 255.0;

    let cases = [
        WallCase {
            label: "flat mid-gray 0.50",
            base: vec![0.50_f32; (width * height) as usize],
            sigma,
            max_mean_mag: 0.05,
            max_gt_half: 0.01,
            seed_base: 1100,
        },
        WallCase {
            label: "flat bright 0.78",
            base: vec![0.78_f32; (width * height) as usize],
            sigma,
            max_mean_mag: 0.05,
            max_gt_half: 0.01,
            seed_base: 1120,
        },
        WallCase {
            label: "gently shaded wall",
            base: gently_shaded_wall(width, height),
            sigma,
            max_mean_mag: 0.50,
            max_gt_half: 0.20,
            seed_base: 1140,
        },
    ];

    for case in cases {
        let WallCase {
            label,
            base,
            sigma: case_sigma,
            max_mean_mag,
            max_gt_half,
            seed_base,
        } = case;
        let mut pass = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("new");
        pass.set_subpixel(true);
        for frame in 0..4_u64 {
            let noisy = add_grain(&base, case_sigma, seed_base + frame as u32);
            let buf = client.upload(&noisy).expect("upload frame");
            pass.add_frame(&client, frame, &buf).expect("add frame");
        }

        let flags: Vec<u32> = client.read(pass.pair_ring().flags).expect("read flags");
        let conf: Vec<f32> = client.read(pass.pair_ring().conf_fwd).expect("read conf");
        let flow_fwd: Vec<f32> = client.read(pass.pair_ring().flow_fwd).expect("read flow_fwd");
        let flag_stride = pass.pair_ring().layout.flags_stride_words() as usize;

        for pair_frame in 1..4_u64 {
            let slot = pass.pair_slot(pair_frame).expect("pair slot") as usize;
            assert_eq!(
                flags[slot * flag_stride] & PAIR_FLAG_REPEAT,
                0,
                "{label} pair {pair_frame}: unexpected repeat flag"
            );
            assert_eq!(
                flags[slot * flag_stride] & PAIR_FLAG_CUT,
                0,
                "{label} pair {pair_frame}: unexpected cut flag"
            );
            let med_conf = interior_median_conf(&pass, &conf, pair_frame);
            assert!(
                med_conf > 0.7,
                "{label} pair {pair_frame}: interior median conf {med_conf:.3} <= 0.7"
            );

            let (mean_mag, gt_half_share) = measure_wall_pair(&pass, &flow_fwd, pair_frame);
            assert!(
                mean_mag < max_mean_mag,
                "{label} pair {pair_frame}: mean|mv| = {mean_mag:.4} >= {max_mean_mag}"
            );
            assert!(
                gt_half_share < max_gt_half,
                "{label} pair {pair_frame}: >0.5 px share = {:.2}% >= {:.1}%",
                gt_half_share * 100.0,
                max_gt_half * 100.0
            );
        }
    }

    // Defensive clamp sanity check: `weight_smooth_flat: 0.0 < weight_smooth` must never invert
    // smoothness or emit NaNs on a non-repeat noisy wall pair.
    let flat = vec![0.50_f32; (width * height) as usize];
    let clamp_params = FlowParams {
        weight_smooth_flat: 0.0,
        ..FlowParams::default()
    };
    let mut clamp_pass = FlowPass::new(&client, width, height, 2, 4, clamp_params).expect("clamp pass");
    clamp_pass.set_subpixel(true);
    for frame in 0..2_u64 {
        let noisy = add_grain(&flat, sigma, 1180 + frame as u32);
        let buf = client.upload(&noisy).expect("upload clamp frame");
        clamp_pass
            .add_frame(&client, frame, &buf)
            .expect("add clamp frame");
    }

    let clamp_flags: Vec<u32> = client.read(clamp_pass.pair_ring().flags).expect("clamp flags");
    let clamp_flow: Vec<f32> = client.read(clamp_pass.pair_ring().flow_fwd).expect("clamp flow");
    let clamp_flag_stride = clamp_pass.pair_ring().layout.flags_stride_words() as usize;
    let slot = clamp_pass.pair_slot(1).expect("clamp slot") as usize;
    assert_eq!(
        clamp_flags[slot * clamp_flag_stride] & PAIR_FLAG_REPEAT,
        0,
        "noisy wall sanity pair must not short-circuit as repeat"
    );
    assert_eq!(
        clamp_flags[slot * clamp_flag_stride] & PAIR_FLAG_CUT,
        0,
        "noisy wall sanity pair must not false-cut"
    );
    assert!(
        clamp_flow.iter().all(|component| component.is_finite()),
        "weight_smooth_flat=0.0 must produce finite flows"
    );
}

fn render_moving_objects_frame(width: u32, height: u32, frame: u64) -> Vec<f32> {
    let mut plane = vec![0.0_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            let subtle_bg = 0.50 + 0.015 * (col as f32 * 0.23).sin() * (row as f32 * 0.19).cos();
            plane[(row * width + col) as usize] = subtle_bg;
        }
    }
    let step = frame as i32;

    // 16x16 high-contrast textured patch starting at (40, 48) translating [+6, -3] px/frame.
    let obj_x0 = 40 + 6 * step;
    let obj_y0 = 48 - 3 * step;
    for local_y in 0..16_i32 {
        for local_x in 0..16_i32 {
            let px = obj_x0 + local_x;
            let py = obj_y0 + local_y;
            if px >= 0 && px < width as i32 && py >= 0 && py < height as i32 {
                let is_border = local_x == 0 || local_x == 15 || local_y == 0 || local_y == 15;
                let value = if is_border {
                    0.08
                } else {
                    let pattern = 0.5
                        + 0.35 * (local_x as f32 * 0.95).sin() * (local_y as f32 * 0.85).cos()
                        + 0.15 * ((local_x + local_y) as f32 * 1.1).cos();
                    (0.15 + 0.70 * pattern.clamp(0.0, 1.0)).clamp(0.0, 1.0)
                };
                plane[(py as u32 * width + px as u32) as usize] = value;
            }
        }
    }

    // Thin 8x24 dark bar (0.12, 2 L1-blocks wide) starting at (96, 72) translating [+8, 0] px/frame.
    let bar_x0 = 96 + 8 * step;
    let bar_y0 = 72_i32;
    for local_y in 0..24_i32 {
        for local_x in 0..8_i32 {
            let px = bar_x0 + local_x;
            let py = bar_y0 + local_y;
            if px >= 0 && px < width as i32 && py >= 0 && py < height as i32 {
                plane[(py as u32 * width + px as u32) as usize] = 0.12;
            }
        }
    }

    plane
}

#[test]
fn flow_pass_tracks_small_moving_object_and_thin_bar_on_static_background() {
    let client = test_gpu_client();
    let (width, height) = (192_u32, 128_u32);

    let regimes: [(&str, f32, f32, f32, bool, u32); 2] = [
        ("clean", 0.0, 0.05, 1.0, true, 1200),
        ("sigma=3.5/255", 3.5 / 255.0, 0.40, 1.5, false, 1220),
    ];

    for (label, sigma, max_bg_mag, max_obj_epe, check_thin_bar, seed_base) in regimes {
        let mut pass = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("new");
        pass.set_subpixel(true);
        for frame in 0..4_u64 {
            let clean = render_moving_objects_frame(width, height, frame);
            let plane = add_grain(&clean, sigma, seed_base + frame as u32);
            let buf = client.upload(&plane).expect("upload frame");
            pass.add_frame(&client, frame, &buf).expect("add frame");
        }

        let flags: Vec<u32> = client.read(pass.pair_ring().flags).expect("read flags");
        let flow_fwd: Vec<f32> = client.read(pass.pair_ring().flow_fwd).expect("read flow_fwd");
        let flag_stride = pass.pair_ring().layout.flags_stride_words() as usize;
        let flow_stride = pass.pair_ring().layout.flow_stride_words() as usize;
        let l1_w = pass.guide_layout().l1().width as i32;
        let l1_h = pass.guide_layout().l1().height as i32;

        for pair_frame in 1..4_u64 {
            let slot = pass.pair_slot(pair_frame).expect("pair slot") as usize;
            assert_eq!(
                flags[slot * flag_stride] & PAIR_FLAG_REPEAT,
                0,
                "{label} pair {pair_frame}: unexpected repeat flag"
            );
            assert_eq!(
                flags[slot * flag_stride] & PAIR_FLAG_CUT,
                0,
                "{label} pair {pair_frame}: unexpected cut flag"
            );

            let slice = &flow_fwd[slot * flow_stride..(slot + 1) * flow_stride];
            let prev_step = (pair_frame - 1) as i32;
            let curr_step = pair_frame as i32;

            let prev_obj = (40 + 6 * prev_step, 48 - 3 * prev_step);
            let curr_obj = (40 + 6 * curr_step, 48 - 3 * curr_step);
            let prev_bar = (96 + 8 * prev_step, 72);
            let curr_bar = (96 + 8 * curr_step, 72);

            let mut bg_mag_sum = 0.0_f32;
            let mut bg_count = 0_usize;
            let mut obj_epes = Vec::new();
            let mut bar_epes = Vec::new();

            for by in 3..(l1_h - 3) {
                for bx in 3..(l1_w - 3) {
                    let block = (by * l1_w + bx) as usize;
                    let vx = slice[block * 2];
                    let vy = slice[block * 2 + 1];
                    let px = bx * 4;
                    let py = by * 4;

                    let inside_obj =
                        px >= prev_obj.0 && px < prev_obj.0 + 16 && py >= prev_obj.1 && py < prev_obj.1 + 16;
                    let inside_bar = px >= prev_bar.0
                        && px < prev_bar.0 + 8
                        && py >= prev_bar.1 + 4
                        && py < prev_bar.1 + 20;

                    if inside_obj {
                        obj_epes.push((vx - 6.0).hypot(vy - -3.0));
                    }

                    if inside_bar {
                        bar_epes.push((vx - 8.0).hypot(vy));
                    }

                    let near_rect = |rect: (i32, i32), rect_w: i32, rect_h: i32| -> bool {
                        px >= rect.0 - 12
                            && px < rect.0 + rect_w + 12
                            && py >= rect.1 - 12
                            && py < rect.1 + rect_h + 12
                    };
                    if !near_rect(prev_obj, 16, 16)
                        && !near_rect(curr_obj, 16, 16)
                        && !near_rect(prev_bar, 8, 24)
                        && !near_rect(curr_bar, 8, 24)
                    {
                        bg_mag_sum += vx.hypot(vy);
                        bg_count += 1;
                    }
                }
            }

            let bg_mean_mag = bg_mag_sum / bg_count as f32;
            obj_epes.sort_by(f32::total_cmp);
            let obj_median_epe = obj_epes[obj_epes.len() / 2];

            assert!(
                bg_mean_mag < max_bg_mag,
                "{label} pair {pair_frame}: static bg mean|mv| = {bg_mean_mag:.4} >= {max_bg_mag}"
            );
            assert!(
                obj_median_epe <= max_obj_epe,
                "{label} pair {pair_frame}: 16x16 moving object median EPE = {obj_median_epe:.4} > {max_obj_epe}"
            );

            if check_thin_bar {
                bar_epes.sort_by(f32::total_cmp);
                let bar_median_epe = bar_epes[bar_epes.len() / 2];
                assert!(
                    bar_median_epe <= 1.0,
                    "{label} pair {pair_frame}: thin 8x24 bar median EPE = {bar_median_epe:.4} > 1.0"
                );
            }
        }
    }
}
