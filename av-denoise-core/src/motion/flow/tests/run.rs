use super::{ar1_noise, gaussian_noise, pack_native_chroma, rich_still};
use crate::SampleFormat;
use crate::engine::align::StorageAlign;
use crate::motion::chroma_map::Subsampling;
use crate::motion::flow::constants::{PAIR_FLAG_CUT, PAIR_FLAG_REPEAT};
use crate::motion::flow::guide::{ChromaInput, GuideLayout};
use crate::motion::flow::params::FlowParams;
use crate::motion::flow::ring::{FlowRing, FlowRingLayout};
use crate::motion::flow::run::{FlowPass, pair_skips_indirect_tuning};
use crate::motion::pass::constants::STATS_CUT;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::harness::Still;
use crate::testing::test_gpu_client;
use crate::tune::sites::{FLOW_IC_SUBPIXEL, FlowIcSubpixelCandidate, flow_ic_subpixel_key};
use crate::tune::{
    DeviceLimits,
    EngineKernels,
    KernelSelector,
    Legality,
    SiteCandidate,
    TuneLedger,
    TunePhase,
};

fn bilinear_shift(still: &Still, dx: f32, dy: f32) -> Vec<f32> {
    let (width, height) = (still.width, still.height);
    let mut out = vec![0.0_f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let sx = (x as f32 - dx).clamp(0.0, (width - 1) as f32);
            let sy = (y as f32 - dy).clamp(0.0, (height - 1) as f32);
            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let x1 = (x0 + 1).min(width - 1);
            let y1 = (y0 + 1).min(height - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let v00 = still.luma[(y0 * width + x0) as usize];
            let v10 = still.luma[(y0 * width + x1) as usize];
            let v01 = still.luma[(y1 * width + x0) as usize];
            let v11 = still.luma[(y1 * width + x1) as usize];
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            out[(y * width + x) as usize] = top + (bot - top) * fy;
        }
    }

    out
}

#[test]
fn flow_pass_tracks_pan_dark_and_anime_3s_end_to_end() {
    let client = test_gpu_client();
    let (width, height) = (192u32, 128u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let grid = fine_motion_ctx(width, height, 2, align);
    let still = rich_still(width, height);

    // Non-multiple-of-4 integer pan `[6, -3]` with `subpixel = false`.
    let mut pass_int = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("new");
    pass_int.set_subpixel(false);
    for f in 0..3u64 {
        let data = bilinear_shift(&still, 6.0 * f as f32, -3.0 * f as f32);
        let buf = client.upload(&data).expect("upload");
        pass_int.add_frame(&client, f, &buf).expect("add frame");
    }

    let out_v = client
        .alloc(2 * grid.mv_field_bytes_per_neighbour())
        .expect("out_v");
    let out_c = client
        .alloc(2 * grid.confidence_bytes_per_neighbour())
        .expect("out_c");
    pass_int
        .compose_window(&client, 1, &[0, 2], &grid, &out_v, &out_c, None)
        .expect("compose int");

    let vecs: Vec<i32> = client.read(&out_v).expect("read vecs");
    let confs: Vec<f32> = client.read(&out_c).expect("read confs");
    let mv_stride = grid.mv_stride() as usize;
    let conf_stride = grid.conf_stride() as usize;
    let mut errors = Vec::new();
    for by in 4..(grid.blocks_y - 4) {
        for bx in 6..(grid.blocks_x - 6) {
            let b = (by * grid.blocks_x + bx) as usize;
            let vx = vecs[mv_stride + b * 2] as f32;
            let vy = vecs[mv_stride + b * 2 + 1] as f32;
            errors.push(((vx - 6.0).powi(2) + (vy - -3.0).powi(2)).sqrt());
            assert!(
                confs[conf_stride + b] > 0.5,
                "consistent pan must have high conf_fb"
            );
        }
    }
    errors.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    assert!(
        errors[errors.len() / 2] < 0.25,
        "integer pan median EPE {} >= 0.25",
        errors[errors.len() / 2]
    );

    // Fractional pan `[2.5, 0.25]` with `subpixel = true`.
    let mut pass_sub = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("new");
    pass_sub.set_subpixel(true);
    for f in 0..3u64 {
        let data = bilinear_shift(&still, 2.5 * f as f32, 0.25 * f as f32);
        let buf = client.upload(&data).expect("upload");
        pass_sub.add_frame(&client, f, &buf).expect("add frame");
    }

    let out_sub = client
        .alloc(2 * grid.mv_field_bytes_per_neighbour())
        .expect("out_sub");
    pass_sub
        .compose_window(&client, 1, &[0, 2], &grid, &out_v, &out_c, Some(&out_sub))
        .expect("compose sub");

    let sub_vecs: Vec<f32> = client.read(&out_sub).expect("read subpixel total");
    let mut sub_errors = Vec::new();
    for by in 4..(grid.blocks_y - 4) {
        for bx in 4..(grid.blocks_x - 4) {
            let b = (by * grid.blocks_x + bx) as usize;
            let vx = sub_vecs[mv_stride + b * 2];
            let vy = sub_vecs[mv_stride + b * 2 + 1];
            sub_errors.push(((vx - 2.5).powi(2) + (vy - 0.25).powi(2)).sqrt());
        }
    }
    sub_errors.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    assert!(
        sub_errors[sub_errors.len() / 2] < 0.20,
        "fractional pan median EPE {} >= 0.20",
        sub_errors[sub_errors.len() / 2]
    );

    // 3s held frames + 32 px cel jump -> PAIR_FLAG_REPEAT on held pairs, zero false cuts.
    let cel = Still::anime_cel(width, height);
    let pose0 = client.upload(&cel.luma).expect("pose0");
    let pose1 = client.upload(&bilinear_shift(&cel, 32.0, 0.0)).expect("pose1");
    let mut pass_3s = FlowPass::new(&client, width, height, 2, 10, FlowParams::default()).expect("new");
    pass_3s.set_subpixel(false);
    // Frames 0, 1, 2 = pose0; frames 3, 4, 5 = pose1.
    for f in 0..6u64 {
        let buf = if f < 3 { &pose0 } else { &pose1 };
        pass_3s.add_frame(&client, f, buf).expect("add 3s");
    }

    let flags: Vec<u32> = client.read(pass_3s.pair_ring().flags).expect("read flags");
    let flag_stride = pass_3s.pair_ring().layout.flags_stride_words() as usize;
    let slot_hold1 = pass_3s.pair_slot(1).expect("pair 1") as usize;
    let slot_jump = pass_3s.pair_slot(3).expect("pair 3") as usize;
    assert_eq!(
        flags[slot_hold1 * flag_stride] & PAIR_FLAG_REPEAT,
        PAIR_FLAG_REPEAT
    );
    assert_eq!(
        flags[slot_jump * flag_stride] & PAIR_FLAG_CUT,
        0,
        "32 px cel jump must not false-cut"
    );
}

#[test]
fn flow_pass_detects_dark_scene_cut_and_resets_cleanly() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let still_a = rich_still(width, height);
    let dark_a: Vec<f32> = still_a
        .luma
        .iter()
        .map(|&v| (18.0 + v * 17.0).round().clamp(18.0, 35.0) / 255.0)
        .collect();
    let mut dark_b = vec![0.0_f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let fx = (width - 1 - x) as f32 * 0.43 + 1.1;
            let fy = (height - 1 - y) as f32 * 0.37 + 0.5;
            let v = 0.5 + 0.45 * (fx.cos() * fy.sin());
            dark_b[(y * width + x) as usize] = (18.0 + v * 17.0).round().clamp(18.0, 35.0) / 255.0;
        }
    }

    let mut pass = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("new");
    let buf_a = client.upload(&dark_a).expect("a");
    let buf_b = client.upload(&dark_b).expect("b");
    pass.add_frame(&client, 0, &buf_a).expect("f0");
    pass.add_frame(&client, 1, &buf_b).expect("f1 cut");

    let scene_lags = pass.alloc_scene_lags(&client).expect("alloc scene lags");
    pass.compose_scene_lags(&client, 0, &[1], &scene_lags)
        .expect("compose cut");
    let stats: Vec<u32> = client.read(&scene_lags.stats).expect("read stats");
    assert_eq!(
        stats[STATS_CUT as usize], 1,
        "dark scene cut must set STATS_CUT = 1"
    );

    // Reset must produce bit-identical output to a freshly constructed FlowPass.
    pass.reset(&client).expect("reset");
    let mut fresh = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("fresh");
    let moved = client
        .upload(&bilinear_shift(&still_a, 4.0, -2.0))
        .expect("moved");
    let base = client.upload(&still_a.luma).expect("base");
    pass.add_frame(&client, 0, &base).expect("p0");
    pass.add_frame(&client, 1, &moved).expect("p1");
    fresh.add_frame(&client, 0, &base).expect("f0");
    fresh.add_frame(&client, 1, &moved).expect("f1");

    let reset_fwd: Vec<f32> = client.read(pass.pair_ring().flow_fwd).expect("read reset");
    let fresh_fwd: Vec<f32> = client.read(fresh.pair_ring().flow_fwd).expect("read fresh");
    let slot = pass.pair_slot(1).expect("slot 1") as usize;
    let stride = pass.pair_ring().layout.flow_stride_words() as usize;
    let to_bits = |slice: &[f32]| -> Vec<u32> { slice.iter().map(|v| v.to_bits()).collect() };
    assert_eq!(
        to_bits(&reset_fwd[slot * stride..(slot + 1) * stride]),
        to_bits(&fresh_fwd[slot * stride..(slot + 1) * stride]),
        "reset FlowPass must be bit-identical to a freshly constructed one"
    );
}

#[test]
fn flow_pass_handles_odd_dimensions_and_4k_l4_layout() {
    let client = test_gpu_client();
    for &(width, height) in &[(33u32, 17u32), (70, 45)] {
        let mut pass = FlowPass::new(&client, width, height, 2, 6, FlowParams::default()).expect("odd");
        let f0: Vec<f32> = (0..(width * height))
            .map(|i| ((i * 29) % 251) as f32 / 255.0)
            .collect();
        let f1: Vec<f32> = (0..(width * height))
            .map(|i| (((i + 3) * 29) % 251) as f32 / 255.0)
            .collect();
        let b0 = client.upload(&f0).expect("b0");
        let b1 = client.upload(&f1).expect("b1");
        pass.add_frame(&client, 0, &b0).expect("add 0");
        pass.add_frame(&client, 1, &b1).expect("add 1");

        let fwd: Vec<f32> = client.read(pass.pair_ring().flow_fwd).expect("read fwd");
        let conf: Vec<f32> = client.read(pass.pair_ring().conf_fwd).expect("read conf");
        assert!(fwd.iter().all(|v| v.is_finite()));
        assert!(conf.iter().all(|v| v.is_finite()));
    }

    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let mem_1080p_luma = FlowPass::memory_bytes(1920, 1080, 2 * 8 + 8 + 4, false, align);
    let mem_1080p_chroma = FlowPass::memory_bytes(1920, 1080, 2 * 8 + 8 + 4, true, align);
    assert!(
        mem_1080p_luma < 220 * 1024 * 1024,
        "1080p R=8 luma FlowPass VRAM {} bytes must be < 220 MB",
        mem_1080p_luma
    );
    assert!(
        mem_1080p_chroma < 220 * 1024 * 1024,
        "1080p R=8 chroma FlowPass VRAM {} bytes must be < 220 MB",
        mem_1080p_chroma
    );
    assert_eq!(
        mem_1080p_chroma - mem_1080p_luma,
        2 * GuideLayout::new(1920, 1080).chroma_bytes(),
        "chroma FlowPass VRAM delta must equal 2 * GuideLayout::chroma_bytes()"
    );

    let pass_4k = FlowPass::new(&client, 3840, 2160, 2, 4, FlowParams::default()).expect("4k");
    assert!(pass_4k.guide_layout().has_l4());
}

#[test]
fn flow_pass_static_flat_high_grain_does_not_false_cut() {
    use crate::testing::signals::noisy_field_over;

    let client = test_gpu_client();
    let (width, height) = (160u32, 160u32);
    let flat_clean = vec![0.5f32; (width * height) as usize];
    let mut pass = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("flat");
    for frame in 0..3u64 {
        let noisy = noisy_field_over(&flat_clean, width, height, 0.06, 100 + frame as u32);
        let buf = client.upload(&noisy).expect("upload flat");
        pass.add_frame(&client, frame, &buf).expect("add flat");
    }

    let slot = pass.pair_slot(1).expect("slot 1") as usize;
    let flags: Vec<u32> = client.read(pass.pair_ring().flags).expect("flags flat");
    let flag_stride = pass.pair_ring().layout.flags_stride_words() as usize;
    let conf: Vec<f32> = client.read(pass.pair_ring().conf_fwd).expect("conf flat");
    let conf_stride = pass.pair_ring().layout.conf_stride_words() as usize;
    let conf_slice = &conf[slot * conf_stride..(slot + 1) * conf_stride];
    let pos_share = conf_slice.iter().filter(|&&c| c > 0.25).count() as f32 / conf_slice.len() as f32;

    assert_eq!(
        flags[slot * flag_stride] & PAIR_FLAG_CUT,
        0,
        "static flat high-grain clip must not false-cut"
    );
    assert!(
        pos_share > 0.50,
        "static flat high-grain clip must keep high confident share, got {pos_share}"
    );
}

fn dark_still_from_seed(width: u32, height: u32, variant: u32) -> Still {
    let base = rich_still(width, height);
    let mut luma = vec![0.0_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            let value = match variant {
                0 => base.luma[(row * width + col) as usize],
                1 => {
                    let fx = (width - 1 - col) as f32 * 0.31 + 1.3;
                    let fy = (height - 1 - row) as f32 * 0.27 + 0.7;
                    0.5 + 0.45 * (fx.cos() * fy.sin())
                },
                _ => {
                    let flipped_row = height - 1 - row;
                    let flipped_col = width - 1 - col;
                    1.0 - base.luma[(flipped_row * width + flipped_col) as usize]
                },
            };
            luma[(row * width + col) as usize] = (18.0 + value * 17.0).clamp(18.0, 35.0) / 255.0;
        }
    }

    Still { width, height, luma }
}

fn interior_median_conf(pass: &FlowPass, conf: &[f32], pair_frame: u64) -> f32 {
    let slot = pass.pair_slot(pair_frame).expect("pair slot") as usize;
    let conf_stride = pass.pair_ring().layout.conf_stride_words() as usize;
    let l1_w = pass.guide_layout().l1().width as usize;
    let l1_h = pass.guide_layout().l1().height as usize;
    let slice = &conf[slot * conf_stride..(slot + 1) * conf_stride];

    let mut interior = Vec::new();
    for row in 3..(l1_h - 3) {
        for col in 3..(l1_w - 3) {
            interior.push(slice[row * l1_w + col]);
        }
    }
    interior.sort_by(f32::total_cmp);
    interior[interior.len() / 2]
}

#[test]
fn dark_low_and_dark_fade_under_heavy_grain_produce_zero_false_cuts() {
    let client = test_gpu_client();
    let (width, height) = (192u32, 128u32);
    let rich = rich_still(width, height);
    let dark_low = dark_still_from_seed(width, height, 0);
    let dark_fade = Still {
        width,
        height,
        luma: rich.luma.iter().map(|&v| 0.08 + v * 0.14).collect(),
    };

    for &(fade, label, ref still) in &[
        (1.0_f32, "dark_low", dark_low),
        (0.85_f32, "dark_fade", dark_fade),
    ] {
        for (grain_idx, &grain) in [2.0_f32, 6.0, 12.0, 20.0].iter().enumerate() {
            let mut pass = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("new");
            let mut gain = 1.0_f32;
            for frame in 0..5u64 {
                let shifted = bilinear_shift(still, 3.0 * frame as f32, frame as f32);
                let noise = gaussian_noise(
                    (width * height) as usize,
                    grain / 255.0,
                    700 + grain_idx as u32 * 16 + frame as u32,
                );
                let plane: Vec<f32> = shifted
                    .into_iter()
                    .zip(noise)
                    .map(|(pixel, n)| (pixel * gain + n).clamp(0.0, 1.0))
                    .collect();
                let buf = client.upload(&plane).expect("upload frame");
                pass.add_frame(&client, frame, &buf).expect("add frame");
                gain *= fade;
            }

            let flags: Vec<u32> = client.read(pass.pair_ring().flags).expect("read flags");
            let conf: Vec<f32> = client.read(pass.pair_ring().conf_fwd).expect("read conf");
            let flag_stride = pass.pair_ring().layout.flags_stride_words() as usize;

            let mut conf_sum = 0.0_f32;
            for pair_frame in 1..5u64 {
                let slot = pass.pair_slot(pair_frame).expect("pair slot") as usize;
                assert_eq!(
                    flags[slot * flag_stride] & PAIR_FLAG_CUT,
                    0,
                    "{label} grain={grain}/255 pair {pair_frame}: unexpected false cut"
                );
                conf_sum += interior_median_conf(&pass, &conf, pair_frame);
            }
            let mean_conf = conf_sum * 0.25;
            if grain <= 12.0 {
                assert!(
                    mean_conf > 0.5,
                    "{label} grain={grain}/255: mean median conf_fwd {mean_conf:.3} <= 0.5"
                );
            } else {
                assert!(
                    mean_conf > 0.0,
                    "{label} grain={grain}/255: mean median conf_fwd {mean_conf:.3} <= 0.0"
                );
            }
        }
    }
}

#[test]
fn dark_cut_retains_full_hit_rate_with_zero_false_cuts_across_grain() {
    let client = test_gpu_client();
    let (width, height) = (192u32, 128u32);
    let scene_a = dark_still_from_seed(width, height, 0);
    let scene_b = dark_still_from_seed(width, height, 1);
    let scene_c = dark_still_from_seed(width, height, 2);

    for (grain_idx, &grain) in [2.0_f32, 6.0, 12.0, 20.0].iter().enumerate() {
        let mut pass = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("new");
        let clean_frames = [
            scene_a.luma.clone(),
            bilinear_shift(&scene_a, 3.0, 1.0),
            scene_b.luma.clone(),
            bilinear_shift(&scene_b, -2.0, 1.0),
            scene_c.luma.clone(),
        ];

        for (frame, clean) in clean_frames.into_iter().enumerate() {
            let noise = gaussian_noise(
                (width * height) as usize,
                grain / 255.0,
                800 + grain_idx as u32 * 16 + frame as u32,
            );
            let plane: Vec<f32> = clean
                .into_iter()
                .zip(noise)
                .map(|(pixel, n)| (pixel + n).clamp(0.0, 1.0))
                .collect();
            let buf = client.upload(&plane).expect("upload frame");
            pass.add_frame(&client, frame as u64, &buf).expect("add frame");
        }

        let flags: Vec<u32> = client.read(pass.pair_ring().flags).expect("read flags");
        let flag_stride = pass.pair_ring().layout.flags_stride_words() as usize;

        for &non_cut in &[1u64, 3] {
            let slot = pass.pair_slot(non_cut).expect("non-cut slot") as usize;
            assert_eq!(
                flags[slot * flag_stride] & PAIR_FLAG_CUT,
                0,
                "dark_cut grain={grain}/255 pair {non_cut}: unexpected false cut"
            );
        }

        for &true_cut in &[2u64, 4] {
            let slot = pass.pair_slot(true_cut).expect("cut slot") as usize;
            assert_eq!(
                flags[slot * flag_stride] & PAIR_FLAG_CUT,
                PAIR_FLAG_CUT,
                "dark_cut grain={grain}/255 pair {true_cut}: missed true scene cut"
            );
        }
    }
}

#[test]
fn coarse_ar1_and_heavy_white_grain_produce_zero_false_cuts() {
    let client = test_gpu_client();
    let (width, height) = (192u32, 128u32);
    let textured = rich_still(width, height);
    let flat = vec![0.5_f32; (width * height) as usize];

    let regimes: [(&str, f32, f32); 5] = [
        ("ar1_0.04", 0.04, 0.5),
        ("ar1_0.08", 0.08, 0.5),
        ("ar1_0.12", 0.12, 0.5),
        ("white_0.08", 0.08, 0.0),
        ("white_0.12", 0.12, 0.0),
    ];

    for (regime_idx, &(label, sigma, rho)) in regimes.iter().enumerate() {
        for &(is_textured, mode_label) in &[(true, "pan"), (false, "flat")] {
            let mut pass = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("new");
            for frame in 0..4u64 {
                let clean = if is_textured {
                    bilinear_shift(&textured, 4.0 * frame as f32, -2.0 * frame as f32)
                } else {
                    flat.clone()
                };
                let seed = 900 + regime_idx as u32 * 32 + u32::from(is_textured) * 16 + frame as u32;
                let noise = if rho > 0.0 {
                    ar1_noise(width, height, sigma, rho, seed)
                } else {
                    gaussian_noise((width * height) as usize, sigma, seed)
                };
                let plane: Vec<f32> = clean
                    .into_iter()
                    .zip(noise)
                    .map(|(pixel, n)| (pixel + n).clamp(0.0, 1.0))
                    .collect();
                let buf = client.upload(&plane).expect("upload frame");
                pass.add_frame(&client, frame, &buf).expect("add frame");
            }

            let flags: Vec<u32> = client.read(pass.pair_ring().flags).expect("read flags");
            let conf: Vec<f32> = client.read(pass.pair_ring().conf_fwd).expect("read conf");
            let flag_stride = pass.pair_ring().layout.flags_stride_words() as usize;

            let mut conf_sum = 0.0_f32;
            for pair_frame in 1..4u64 {
                let slot = pass.pair_slot(pair_frame).expect("pair slot") as usize;
                assert_eq!(
                    flags[slot * flag_stride] & PAIR_FLAG_CUT,
                    0,
                    "{label} {mode_label} pair {pair_frame}: unexpected false cut"
                );
                conf_sum += interior_median_conf(&pass, &conf, pair_frame);
            }

            if (is_textured && sigma <= 0.08) || rho == 0.0 {
                let mean_conf = conf_sum / 3.0;
                assert!(
                    mean_conf > 0.5,
                    "{label} {mode_label}: mean median conf_fwd {mean_conf:.3} <= 0.5"
                );
            }
        }
    }
}

#[test]
fn isoluminant_chroma_lines_track_motion_without_false_cuts() {
    let client = test_gpu_client();
    let (width, height) = (192u32, 128u32);
    let subsamplings = [
        Subsampling {
            shift_x: 1,
            shift_y: 1,
        },
        Subsampling {
            shift_x: 1,
            shift_y: 0,
        },
        Subsampling {
            shift_x: 0,
            shift_y: 0,
        },
    ];
    let shifts = [(12_i32, 0_i32), (4, -4)];

    for sub in subsamplings {
        let cw = width.div_ceil(1 << sub.shift_x);
        let ch = height.div_ceil(1 << sub.shift_y);
        for &(dx, dy) in &shifts {
            for &delta_y_codes in &[0.0_f32, 1.0, 2.0, 4.0] {
                let mut pass =
                    FlowPass::new_with_chroma(&client, width, height, 2, 8, FlowParams::default(), true)
                        .expect("chroma flow pass");

                for frame in 0..5u64 {
                    let ox = 48_i32 + dx * frame as i32;
                    let oy = 48_i32 + dy * frame as i32;
                    let mut luma = vec![0.5_f32; (width * height) as usize];
                    let mut cb = vec![0.5_f32; (cw * ch) as usize];
                    let mut cr = vec![0.5_f32; (cw * ch) as usize];

                    // Moving 4-px-thick hollow square outline (32x32) with chroma contrast ±64/255.
                    let in_outline = |px: i32, py: i32| -> bool {
                        let lx = px - ox;
                        let ly = py - oy;
                        let inside = (0..32).contains(&lx) && (0..32).contains(&ly);
                        let inner = (4..28).contains(&lx) && (4..28).contains(&ly);
                        inside && !inner
                    };

                    for y in 0..height {
                        for x in 0..width {
                            if in_outline(x as i32, y as i32) {
                                luma[(y * width + x) as usize] = 0.5 + delta_y_codes / 255.0;
                            }
                        }
                    }

                    for cy in 0..ch {
                        for cx in 0..cw {
                            let lx = (cx << sub.shift_x) as i32;
                            let ly = (cy << sub.shift_y) as i32;
                            if in_outline(lx, ly) {
                                let idx = (cy * cw + cx) as usize;
                                cb[idx] = 0.5 + 64.0 / 255.0;
                                cr[idx] = 0.5 - 64.0 / 255.0;
                            }
                        }
                    }

                    let luma_buf = client.upload(&luma).expect("luma");
                    let cb_buf = client
                        .upload(&pack_native_chroma(&cb, SampleFormat::U8))
                        .expect("cb");
                    let cr_buf = client
                        .upload(&pack_native_chroma(&cr, SampleFormat::U8))
                        .expect("cr");
                    pass.add_frame_with_chroma(
                        &client,
                        &KernelSelector::baseline(&client),
                        frame,
                        &luma_buf,
                        ChromaInput::Planes {
                            cb: &cb_buf,
                            cr: &cr_buf,
                            format: SampleFormat::U8,
                            subsampling: sub,
                        },
                    )
                    .expect("add chroma frame");
                }

                let flags: Vec<u32> = client.read(pass.pair_ring().flags).expect("read flags");
                let fwd: Vec<f32> = client.read(pass.pair_ring().flow_fwd).expect("read fwd");
                let conf: Vec<f32> = client.read(pass.pair_ring().conf_fwd).expect("read conf");
                let flag_stride = pass.pair_ring().layout.flags_stride_words() as usize;
                let flow_stride = pass.pair_ring().layout.flow_stride_words() as usize;
                let conf_stride = pass.pair_ring().layout.conf_stride_words() as usize;
                let l1_w = pass.guide_layout().l1().width as i32;

                for pair_frame in 1..5u64 {
                    let slot = pass.pair_slot(pair_frame).expect("pair slot") as usize;
                    let pair_flags = flags[slot * flag_stride];
                    assert_eq!(
                        pair_flags & PAIR_FLAG_REPEAT,
                        0,
                        "sub={sub:?} shift=({dx},{dy}) dY={delta_y_codes} pair {pair_frame}: false repeat"
                    );
                    assert_eq!(
                        pair_flags & PAIR_FLAG_CUT,
                        0,
                        "sub={sub:?} shift=({dx},{dy}) dY={delta_y_codes} pair {pair_frame}: false cut"
                    );

                    // Check EPE and confidence on the moving outline blocks of `pair_frame - 1`.
                    let prev_ox = 48_i32 + dx * (pair_frame as i32 - 1);
                    let prev_oy = 48_i32 + dy * (pair_frame as i32 - 1);
                    let bx0 = prev_ox / 4;
                    let by0 = prev_oy / 4;
                    let mut epes = Vec::new();
                    let mut confs = Vec::new();
                    for dy_b in 0..8 {
                        for dx_b in 0..8 {
                            let on_ring = dx_b == 0 || dx_b == 7 || dy_b == 0 || dy_b == 7;
                            if on_ring {
                                let b = ((by0 + dy_b) * l1_w + (bx0 + dx_b)) as usize;
                                let vx = fwd[slot * flow_stride + b * 2];
                                let vy = fwd[slot * flow_stride + b * 2 + 1];
                                epes.push(((vx - dx as f32).powi(2) + (vy - dy as f32).powi(2)).sqrt());
                                confs.push(conf[slot * conf_stride + b]);
                            }
                        }
                    }
                    epes.sort_by(f32::total_cmp);
                    confs.sort_by(f32::total_cmp);
                    let med_epe = epes[epes.len() / 2];
                    let med_conf = confs[confs.len() / 2];
                    assert!(
                        med_epe <= 1.0,
                        "sub={sub:?} shift=({dx},{dy}) dY={delta_y_codes} pair {pair_frame}: \
                         median EPE {med_epe:.3} > 1.0"
                    );
                    assert!(
                        med_conf > 0.7,
                        "sub={sub:?} shift=({dx},{dy}) dY={delta_y_codes} pair {pair_frame}: \
                         median conf {med_conf:.3} <= 0.7"
                    );
                }
            }
        }
    }
}

#[test]
fn coarse_ar1_075_static_stays_calm_with_zero_false_cuts() {
    let client = test_gpu_client();
    let (width, height) = (384u32, 256u32);
    let mut pass = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("new");
    let sigma = 10.0_f32 / 255.0;
    for frame in 0..4u64 {
        let noise = ar1_noise(width, height, sigma, 0.75, 1700 + frame as u32);
        let plane: Vec<f32> = noise.into_iter().map(|n| (0.5 + n).clamp(0.0, 1.0)).collect();
        let buf = client.upload(&plane).expect("upload");
        pass.add_frame(&client, frame, &buf).expect("add");
    }
    let flags: Vec<u32> = client.read(pass.pair_ring().flags).expect("flags");
    let fwd: Vec<f32> = client.read(pass.pair_ring().flow_fwd).expect("fwd");
    let conf: Vec<f32> = client.read(pass.pair_ring().conf_fwd).expect("conf");
    let flag_stride = pass.pair_ring().layout.flags_stride_words() as usize;
    let flow_stride = pass.pair_ring().layout.flow_stride_words() as usize;
    let conf_stride = pass.pair_ring().layout.conf_stride_words() as usize;

    for pair_frame in 1..4u64 {
        let slot = pass.pair_slot(pair_frame).expect("slot") as usize;
        let is_cut = flags[slot * flag_stride] & PAIR_FLAG_CUT;
        let med_conf = interior_median_conf(&pass, &conf, pair_frame);
        let mut mags: Vec<f32> = fwd[slot * flow_stride..(slot + 1) * flow_stride]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[vx, vy]| vx.hypot(vy))
            .collect();
        mags.sort_by(f32::total_cmp);
        let med_mv = mags[mags.len() / 2];
        let pos_conf = conf[slot * conf_stride..(slot + 1) * conf_stride]
            .iter()
            .filter(|&&c| c > 0.0)
            .count();
        assert!(
            is_cut == 0 && med_mv <= 1.5,
            "pair {pair_frame}: is_cut={is_cut} med_conf={med_conf:.3} med_mv={med_mv:.3} pos_conf={pos_conf}/{conf_stride}"
        );
    }
}

#[test]
fn pair_skips_indirect_tuning_skips_held_repeats_and_reads_nothing_when_idle() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 4, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");

    let stride = ring_layout.flags_stride_words() as usize;
    let mut flags = vec![0_u32; stride * 4];
    flags[0] = 0;
    flags[stride] = PAIR_FLAG_REPEAT;
    client.upload_into(&ring.flags, &flags).expect("upload flags");

    let baseline = KernelSelector::baseline(&client);
    assert!(
        !pair_skips_indirect_tuning(&client, &baseline, &ring, 1).expect("baseline repeat slot"),
        "baseline selector without ledger must never read back flags"
    );

    let ledger = TuneLedger::new(false);
    let selector = KernelSelector::new(
        &client,
        EngineKernels {
            ledger: Some(ledger.clone()),
            ..EngineKernels::default()
        },
    );

    ledger.set_phase(TunePhase::Idle);
    assert!(
        !pair_skips_indirect_tuning(&client, &selector, &ring, 1).expect("idle repeat slot"),
        "Idle phase must return false with zero host readback even when PAIR_FLAG_REPEAT is set"
    );

    for phase in [TunePhase::Census, TunePhase::Tune] {
        ledger.set_phase(phase);
        assert!(
            !pair_skips_indirect_tuning(&client, &selector, &ring, 0).expect("moving slot"),
            "{phase:?} must return false on a moving pair"
        );
        assert!(
            pair_skips_indirect_tuning(&client, &selector, &ring, 1).expect("repeat slot"),
            "{phase:?} must return true on a held repeat pair"
        );
    }
}

fn make_textured_bench_frame(width: u32, height: u32) -> Vec<f32> {
    let mut data = Vec::with_capacity((width * height) as usize);
    for row in 0..height {
        let row_f = row as f32;
        let sin_y1 = (row_f * 0.07).sin();
        let cos_y2 = (row_f * 0.15 + 0.4).cos();
        let sin_y3 = (row_f * 0.27 - 0.8).sin();
        let checker_y = (row / 16) & 1;

        for col in 0..width {
            let col_f = col as f32;
            let waves = 0.18 * (col_f * 0.09).sin() * sin_y1
                + 0.14 * (col_f * 0.17 + row_f * 0.13).cos()
                + 0.12 * (col_f * 0.29 - 0.3).sin() * cos_y2
                + 0.08 * (col_f * 0.23 - row_f * 0.19).cos() * sin_y3;
            let checker = if ((col / 16) & 1) ^ checker_y == 0 {
                0.12
            } else {
                -0.12
            };
            let seed = row * width + col;
            let hash = seed
                .wrapping_mul(2654435761)
                .wrapping_add(seed.wrapping_mul(340573321));
            let noise = (hash as f32 / u32::MAX as f32 - 0.5) * 0.016;
            let sample = (0.5 + waves + checker + noise).clamp(0.0, 1.0);
            data.push(sample);
        }
    }

    data
}

#[test]
fn textured_bench_frame_activates_nearly_all_ic_subpixel_blocks() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let still = make_textured_bench_frame(width, height);
    let mut moved = Vec::with_capacity(still.len());
    for row in still.chunks(width as usize) {
        for col in 0..width as usize {
            moved.push(row[col.saturating_sub(6)]);
        }
    }

    let mut pass = FlowPass::new(&client, width, height, 2, 6, FlowParams::default()).expect("new");
    let still_buf = client.upload(&still).expect("upload still");
    let moved_buf = client.upload(&moved).expect("upload moved");
    pass.add_frame(&client, 0, &still_buf).expect("add frame 0");
    pass.add_frame(&client, 1, &moved_buf).expect("add frame 1");

    let fraction = pass.ic_active_fraction_for_test(&client);
    assert!(
        fraction >= 0.95,
        "textured bench frame should activate >= 95% of IC subpixel blocks, got {:.2}%",
        fraction * 100.0
    );
}

#[test]
fn flow_pass_runs_overridden_ic_subpixel_candidate_via_indirect_dispatch() {
    let client = test_gpu_client();
    let (width, height) = (128_u32, 96_u32);
    let still = make_textured_bench_frame(width, height);
    let mut moved = Vec::with_capacity(still.len());
    for row in still.chunks(width as usize) {
        for col in 0..width as usize {
            moved.push(row[col.saturating_sub(6)]);
        }
    }

    let still_buf = client.upload(&still).expect("upload still");
    let moved_buf = client.upload(&moved).expect("upload moved");
    let baseline_selector = KernelSelector::baseline(&client);

    let mut base_pass = FlowPass::new(&client, width, height, 2, 6, FlowParams::default()).expect("new");
    base_pass
        .add_frame_with_selector(&client, &baseline_selector, 0, &still_buf)
        .expect("base f0");
    base_pass
        .add_frame_with_selector(&client, &baseline_selector, 1, &moved_buf)
        .expect("base f1");

    let base_fwd: Vec<f32> = client
        .read(base_pass.pair_ring().flow_fwd)
        .expect("read base fwd");
    let slot = base_pass.pair_slot(1).expect("pair slot 1") as usize;
    let flow_stride = base_pass.pair_ring().layout.flow_stride_words() as usize;
    let base_slice = &base_fwd[slot * flow_stride..(slot + 1) * flow_stride];

    let limits = DeviceLimits::from_gpu_client(&client);
    let legality = Legality::default();

    for &candidate in FlowIcSubpixelCandidate::ALL {
        if !candidate.fits_device(&limits, &legality) {
            continue;
        }

        let selector = KernelSelector::baseline(&client).with_override(FLOW_IC_SUBPIXEL, candidate.name());
        let mut cand_pass = FlowPass::new(&client, width, height, 2, 6, FlowParams::default()).expect("new");
        cand_pass
            .add_frame_with_selector(&client, &selector, 0, &still_buf)
            .expect("cand f0");
        cand_pass
            .add_frame_with_selector(&client, &selector, 1, &moved_buf)
            .expect("cand f1");

        let cand_fwd: Vec<f32> = client
            .read(cand_pass.pair_ring().flow_fwd)
            .expect("read cand fwd");
        let cand_slice = &cand_fwd[slot * flow_stride..(slot + 1) * flow_stride];

        let mut max_epe = 0.0_f32;
        for (base_vec, cand_vec) in base_slice
            .as_chunks::<2>()
            .0
            .iter()
            .zip(cand_slice.as_chunks::<2>().0.iter())
        {
            let epe = (base_vec[0] - cand_vec[0]).hypot(base_vec[1] - cand_vec[1]);
            assert!(
                epe.is_finite(),
                "candidate {} produced non-finite flow",
                candidate.name()
            );
            max_epe = max_epe.max(epe);
        }

        assert!(
            max_epe <= 0.1,
            "candidate {} max composed flow EPE {max_epe:.4} exceeded 0.1 px",
            candidate.name()
        );
    }
}

#[test]
fn flow_pass_skips_ic_census_on_held_repeat_and_handles_mid_frame_switch() {
    let client = test_gpu_client();
    let (width, height) = (128_u32, 96_u32);
    let params = FlowParams::default();
    let still = make_textured_bench_frame(width, height);
    let mut moved1 = Vec::with_capacity(still.len());
    let mut moved2 = Vec::with_capacity(still.len());
    for row in still.chunks(width as usize) {
        for col in 0..width as usize {
            moved1.push(row[col.saturating_sub(4)]);
            moved2.push(row[col.saturating_sub(8)]);
        }
    }

    let f0 = client.upload(&still).expect("upload f0");
    let f1 = client.upload(&moved1).expect("upload f1");
    let f2 = client.upload(&moved2).expect("upload f2");

    let ledger = TuneLedger::new(false);
    ledger.set_phase(TunePhase::Census);
    let selector = KernelSelector::new(
        &client,
        EngineKernels {
            ledger: Some(ledger.clone()),
            ..EngineKernels::default()
        },
    );

    let mut pass = FlowPass::new(&client, width, height, 2, 6, params).expect("new");
    pass.add_frame_with_selector(&client, &selector, 0, &f0)
        .expect("f0");
    pass.add_frame_with_selector(&client, &selector, 1, &f1)
        .expect("f1 moved");
    pass.add_frame_with_selector(&client, &selector, 2, &f1)
        .expect("f2 held repeat");

    let ic_key = flow_ic_subpixel_key(width, height, params.ic_iters);
    let census = ledger.take_census();
    let entry = census
        .get(&ic_key)
        .expect("FLOW_IC_SUBPIXEL must be observed during moving census frame");
    assert_eq!(
        entry.launches, 1,
        "held repeat pair 1->2 must skip IC census launch (got {} launches)",
        entry.launches
    );

    ledger.set_phase(TunePhase::Tune);
    ledger.set_target(ic_key.clone());
    pass.add_frame_with_selector(&client, &selector, 3, &f2)
        .expect("f3 tune moving pair");

    assert!(
        ledger.target_settled(),
        "FLOW_IC_SUBPIXEL target must settle during moving tune frame"
    );
    assert!(
        !ledger.failed().contains(&ic_key),
        "FLOW_IC_SUBPIXEL tuning must succeed without failure"
    );
}
