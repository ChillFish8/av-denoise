use super::gaussian_noise;
use crate::engine::align::StorageAlign;
use crate::gpu::shader_index::FLOW_PM_L0_INT_REFINE;
use crate::gpu::{IndirectLaunch, WORD_BYTES};
use crate::motion::flow::guide::{ChromaInput, GuideLayout, GuideRing, build_guide_frame};
use crate::motion::flow::params::FlowParams;
use crate::motion::flow::patchmatch::{PatchMatchScratch, run_patchmatch};
use crate::motion::flow::repeat::{RepeatScratch, run_repeat_check};
use crate::motion::flow::ring::{FlowRing, FlowRingLayout};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::harness::Still;
use crate::testing::test_gpu_client;

fn rich_still(width: u32, height: u32) -> Still {
    // Multi-scale non-periodic value noise (octaves at 32, 16, 8, 4 px) so every coarse and fine
    // pyramid level carries unique, non-aliasing structure.
    let hash2 = |gx: i32, gy: i32, seed: u32| -> f32 {
        let mut state = (gx as u32)
            .wrapping_mul(374_761_393)
            .wrapping_add((gy as u32).wrapping_mul(668_265_263))
            .wrapping_add(seed.wrapping_mul(1_442_695_041));
        state = (state ^ (state >> 13)).wrapping_mul(1_274_126_177);
        state ^= state >> 16;
        (state & 0xFFFF) as f32 / 65535.0
    };
    let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
    let sample_octave = |x: f32, y: f32, cell: f32, seed: u32| -> f32 {
        let fx = x / cell;
        let fy = y / cell;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = smooth(fx - x0 as f32);
        let ty = smooth(fy - y0 as f32);
        let v00 = hash2(x0, y0, seed);
        let v10 = hash2(x0 + 1, y0, seed);
        let v01 = hash2(x0, y0 + 1, seed);
        let v11 = hash2(x0 + 1, y0 + 1, seed);
        let top = v00 + (v10 - v00) * tx;
        let bot = v01 + (v11 - v01) * tx;
        top + (bot - top) * ty
    };

    let mut luma = vec![0.0_f32; (width * height) as usize];
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for y in 0..height {
        for x in 0..width {
            let xf = x as f32;
            let yf = y as f32;
            let val = 0.40 * sample_octave(xf, yf, 32.0, 1)
                + 0.30 * sample_octave(xf, yf, 16.0, 2)
                + 0.20 * sample_octave(xf, yf, 8.0, 3)
                + 0.10 * sample_octave(xf, yf, 4.0, 4);
            min_v = min_v.min(val);
            max_v = max_v.max(val);
            luma[(y * width + x) as usize] = val;
        }
    }
    let span = (max_v - min_v).max(1e-6);
    for sample in &mut luma {
        *sample = ((*sample - min_v) / span).clamp(0.0, 1.0);
    }

    Still { width, height, luma }
}

fn shift_plane(still: &Still, dx: i32, dy: i32) -> Vec<f32> {
    let (width, height) = (still.width, still.height);
    let mut out = vec![0.0_f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let sx = (x as i32 - dx).clamp(0, width as i32 - 1) as u32;
            let sy = (y as i32 - dy).clamp(0, height as i32 - 1) as u32;
            out[(y * width + x) as usize] = still.luma[(sy * width + sx) as usize];
        }
    }
    out
}

fn run_pair_pm(
    frame0: &[f32],
    frame1: &[f32],
    width: u32,
    height: u32,
    frame_idx: u32,
) -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
    let client = test_gpu_client();
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 2, align);
    let ring = FlowRing::new(&client, ring_layout).expect("flow ring");
    let guides = GuideRing::new(&client, &layout, false).expect("guide ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let repeat_scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    repeat_scratch.reset(&client).expect("reset scratch");
    let pm_scratch = PatchMatchScratch::new(&client, &layout).expect("pm scratch");
    let params = FlowParams::default();

    let buf0 = client.upload(frame0).expect("upload frame0");
    let buf1 = client.upload(frame1).expect("upload frame1");
    build_guide_frame(
        &client,
        &buf0,
        0,
        None,
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        params.census_tau_min,
        params.census_tau_scale,
    )
    .expect("guide 0");
    build_guide_frame(
        &client,
        &buf1,
        1,
        Some(0),
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        params.census_tau_min,
        params.census_tau_scale,
    )
    .expect("guide 1");

    run_repeat_check(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        0,
        false,
        &ring,
        &repeat_scratch,
        false,
        &placeholder,
    )
    .expect("repeat check");

    let out_buf = run_patchmatch(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        &ring,
        &repeat_scratch,
        &pm_scratch,
        frame_idx,
        &params,
        false,
        &placeholder,
    )
    .expect("run patchmatch");

    let raw: Vec<f32> = client.read(out_buf).expect("read pm output");
    let l1_blocks = (layout.l1().width * layout.l1().height) as usize;
    let dir_stride = pm_scratch.dir_stride_words() as usize;
    let fwd: Vec<[f32; 2]> = (0..l1_blocks).map(|i| [raw[i * 3], raw[i * 3 + 1]]).collect();
    let bwd: Vec<[f32; 2]> = (0..l1_blocks)
        .map(|i| [raw[dir_stride + i * 3], raw[dir_stride + i * 3 + 1]])
        .collect();

    (fwd, bwd)
}

#[test]
fn tracks_large_pan_up_to_96_px_without_global_camera_model() {
    let (width, height) = (384u32, 192u32);
    let still = rich_still(width, height);
    let frame1 = shift_plane(&still, 64, -24);
    let (fwd, bwd) = run_pair_pm(&still.luma, &frame1, width, height, 1);

    let layout = GuideLayout::new(width, height);
    let (l1_w, l1_h) = (layout.l1().width, layout.l1().height);
    let mut fwd_good = 0usize;
    let mut bwd_good = 0usize;
    let mut total = 0usize;
    for by in 8..(l1_h - 8) {
        for bx in 20..(l1_w - 20) {
            let idx = (by * l1_w + bx) as usize;
            total += 1;
            if (fwd[idx][0] - 64.0).abs() <= 1.0 && (fwd[idx][1] - -24.0).abs() <= 1.0 {
                fwd_good += 1;
            }
            if (bwd[idx][0] - -64.0).abs() <= 1.0 && (bwd[idx][1] - 24.0).abs() <= 1.0 {
                bwd_good += 1;
            }
        }
    }

    let fwd_ratio = fwd_good as f32 / total as f32;
    let bwd_ratio = bwd_good as f32 / total as f32;
    let center_idx = ((l1_h / 2) * l1_w + l1_w / 2) as usize;
    assert!(
        fwd_ratio >= 0.95,
        "expected >= 95% forward accuracy, got {:.1}% (center fwd={:?}, bwd={:?})",
        fwd_ratio * 100.0,
        fwd[center_idx],
        bwd[center_idx]
    );
    assert!(
        bwd_ratio >= 0.95,
        "expected >= 95% backward accuracy, got {:.1}%",
        bwd_ratio * 100.0
    );
}

#[test]
fn tracks_non_multiple_of_4_shift_and_dark_low_contrast_4_code_pan() {
    let (width, height) = (256u32, 192u32);
    let still = rich_still(width, height);
    let shifted = shift_plane(&still, 6, -3);
    let (fwd, _) = run_pair_pm(&still.luma, &shifted, width, height, 1);

    let layout = GuideLayout::new(width, height);
    let (l1_w, l1_h) = (layout.l1().width, layout.l1().height);
    let mut good = 0usize;
    let mut total = 0usize;
    for by in 4..(l1_h - 4) {
        for bx in 4..(l1_w - 4) {
            let idx = (by * l1_w + bx) as usize;
            total += 1;
            if (fwd[idx][0] - 6.0).abs() <= 1.0 && (fwd[idx][1] - -3.0).abs() <= 1.0 {
                good += 1;
            }
        }
    }
    let center_idx = ((l1_h / 2) * l1_w + l1_w / 2) as usize;
    assert!(
        good as f32 / total as f32 >= 0.92,
        "non-multiple-of-4 [6,-3] accuracy {:.1}% < 92% (center fwd={:?})",
        100.0 * good as f32 / total as f32,
        fwd[center_idx]
    );

    // Dark low-contrast 18..35 / 255 pan [10, 3] with sigma = 2/255 grain.
    let dark_luma: Vec<f32> = still
        .luma
        .iter()
        .map(|&v| (18.0 + v * 17.0).round().clamp(18.0, 35.0) / 255.0)
        .collect();
    let dark_still = Still {
        width,
        height,
        luma: dark_luma,
    };
    let n0 = gaussian_noise((width * height) as usize, 2.0 / 255.0, 11);
    let n1 = gaussian_noise((width * height) as usize, 2.0 / 255.0, 22);
    let dark0: Vec<f32> = dark_still
        .luma
        .iter()
        .zip(n0)
        .map(|(&s, n)| (s + n).clamp(0.0, 1.0))
        .collect();
    let dark1: Vec<f32> = shift_plane(&dark_still, 10, 3)
        .into_iter()
        .zip(n1)
        .map(|(s, n)| (s + n).clamp(0.0, 1.0))
        .collect();
    let (dark_fwd, _) = run_pair_pm(&dark0, &dark1, width, height, 2);

    let mut dark_good = 0usize;
    let mut dark_within_2 = 0usize;
    let mut dark_total = 0usize;
    for by in 4..(l1_h - 4) {
        for bx in 4..(l1_w - 4) {
            let idx = (by * l1_w + bx) as usize;
            dark_total += 1;
            let ex = (dark_fwd[idx][0] - 10.0).abs();
            let ey = (dark_fwd[idx][1] - 3.0).abs();
            if ex <= 1.0 && ey <= 1.0 {
                dark_good += 1;
            }
            if ex <= 2.0 && ey <= 2.0 {
                dark_within_2 += 1;
            }
        }
    }
    assert!(
        dark_within_2 as f32 / dark_total as f32 >= 0.92,
        "dark low-contrast [10,3] within ±2 px accuracy {:.1}% < 92%",
        100.0 * dark_within_2 as f32 / dark_total as f32
    );
    assert!(
        dark_good as f32 / dark_total as f32 >= 0.65,
        "dark low-contrast [10,3] pre-smooth ±1 px accuracy {:.1}% < 65%",
        100.0 * dark_good as f32 / dark_total as f32
    );
}

#[test]
fn tracks_multi_layer_anime_parallax_and_propagates_into_flat_cel_interior() {
    let (width, height) = (256u32, 192u32);
    let bg = Still::anime_cel(width, height);
    let (rx, ry, side) = (48u32, 64u32, 64u32);
    let render = |bg_dx: i32, fg_dx: i32, fg_dy: i32| -> Vec<f32> {
        let mut frame = shift_plane(&bg, bg_dx, 0);
        let ox = rx as i32 + fg_dx;
        let oy = ry as i32 + fg_dy;
        for y in 0..height {
            for x in 0..width {
                let lx = x as i32 - ox;
                let ly = y as i32 - oy;
                if lx >= 0 && lx < side as i32 && ly >= 0 && ly < side as i32 {
                    let on_border = lx == 0 || ly == 0 || lx == side as i32 - 1 || ly == side as i32 - 1;
                    frame[(y * width + x) as usize] = if on_border { 0.08 } else { 0.75 };
                }
            }
        }
        frame
    };

    let f0 = render(0, 0, 0);
    let f1 = render(4, 24, -8);
    let (fwd, _) = run_pair_pm(&f0, &f1, width, height, 3);

    let layout = GuideLayout::new(width, height);
    let l1_w = layout.l1().width;

    // Flat foreground cel interior (well inside the 64x64 cel).
    let mut fg_good = 0usize;
    let mut fg_total = 0usize;
    for by in (ry / 4 + 3)..((ry + side) / 4 - 3) {
        for bx in (rx / 4 + 3)..((rx + side) / 4 - 3) {
            let idx = (by * l1_w + bx) as usize;
            fg_total += 1;
            if (fwd[idx][0] - 24.0).abs() <= 2.0 && (fwd[idx][1] - -8.0).abs() <= 2.0 {
                fg_good += 1;
            }
        }
    }
    assert!(
        fg_good as f32 / fg_total as f32 >= 0.80,
        "flat cel interior must inherit foreground [24,-8], got {fg_good}/{fg_total}"
    );

    // Background well away from the cel.
    let mut bg_good = 0usize;
    let mut bg_total = 0usize;
    for by in 2..12 {
        for bx in 4..(l1_w - 4) {
            let idx = (by * l1_w + bx) as usize;
            bg_total += 1;
            if (fwd[idx][0] - 4.0).abs() <= 1.0 && fwd[idx][1].abs() <= 1.0 {
                bg_good += 1;
            }
        }
    }
    assert!(
        bg_good as f32 / bg_total as f32 >= 0.90,
        "background must track [4,0], got {bg_good}/{bg_total}"
    );
}

#[test]
fn patchmatch_is_bit_deterministic_across_repeated_runs() {
    let (width, height) = (160u32, 128u32);
    let still = Still::synthetic(width, height);
    let shifted = shift_plane(&still, 14, -7);
    let (fwd_a, bwd_a) = run_pair_pm(&still.luma, &shifted, width, height, 5);
    let (fwd_b, bwd_b) = run_pair_pm(&still.luma, &shifted, width, height, 5);

    let to_bits =
        |v: &[[f32; 2]]| -> Vec<[u32; 2]> { v.iter().map(|&[x, y]| [x.to_bits(), y.to_bits()]).collect() };
    assert_eq!(
        to_bits(&fwd_a),
        to_bits(&fwd_b),
        "forward flow must be bit-identical"
    );
    assert_eq!(
        to_bits(&bwd_a),
        to_bits(&bwd_b),
        "backward flow must be bit-identical"
    );
}

#[test]
fn l0_int_refine_preserves_chroma_locked_vector_when_l0_is_flat() {
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    struct PmL0RefinePush {
        width: u32,
        height: u32,
        l1_width: u32,
        l1_height: u32,
        dir_stride_words: u32,
    }

    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 2, align);
    let ring = FlowRing::new(&client, ring_layout).expect("flow ring");
    let guides = GuideRing::new(&client, &layout, false).expect("guide ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let repeat_scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    repeat_scratch.reset(&client).expect("reset scratch");
    let pm_scratch = PatchMatchScratch::new(&client, &layout).expect("pm scratch");
    let params = FlowParams::default();

    let n0 = gaussian_noise((width * height) as usize, 6.0 / 255.0, 511);
    let n1 = gaussian_noise((width * height) as usize, 6.0 / 255.0, 512);
    let f0: Vec<f32> = n0.into_iter().map(|n| (0.5 + n).clamp(0.0, 1.0)).collect();
    let f1: Vec<f32> = n1.into_iter().map(|n| (0.5 + n).clamp(0.0, 1.0)).collect();
    let buf0 = client.upload(&f0).expect("f0");
    let buf1 = client.upload(&f1).expect("f1");

    build_guide_frame(
        &client,
        &buf0,
        0,
        None,
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        params.census_tau_min,
        params.census_tau_scale,
    )
    .expect("g0");
    build_guide_frame(
        &client,
        &buf1,
        1,
        Some(0),
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        params.census_tau_min,
        params.census_tau_scale,
    )
    .expect("g1");
    run_repeat_check(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        0,
        false,
        &ring,
        &repeat_scratch,
        false,
        &placeholder,
    )
    .expect("repeat");

    let l1 = layout.l1();
    let l1_blocks = (l1.width * l1.height) as usize;
    let dir_stride = pm_scratch.dir_stride_words() as usize;
    let mut seed_l1 = vec![0.0_f32; dir_stride * 2];
    for b in 0..l1_blocks {
        seed_l1[b * 3] = 3.0;
        seed_l1[b * 3 + 1] = 0.0;
        seed_l1[dir_stride + b * 3] = -3.0;
        seed_l1[dir_stride + b * 3 + 1] = 0.0;
    }
    client
        .upload_into(&pm_scratch.ping, &seed_l1)
        .expect("upload seed l1");

    let push = PmL0RefinePush {
        width,
        height,
        l1_width: l1.width,
        l1_height: l1.height,
        dir_stride_words: pm_scratch.dir_stride_words(),
    };
    let bindings = [
        guides.slot(0).l0.whole(),
        guides.slot(1).l0.whole(),
        pm_scratch.ping.whole(),
        pm_scratch.pong.whole(),
        guides.slot(0).pyramid_sigma.whole(),
        guides.slot(1).pyramid_sigma.whole(),
    ];
    client
        .dispatch_indirect(&IndirectLaunch {
            kernel: &FLOW_PM_L0_INT_REFINE,
            spec: &[],
            push: bytemuck::bytes_of(&push),
            bindings: &bindings,
            indirect: &repeat_scratch.indirect,
            indirect_offset: crate::motion::flow::repeat::IndirectSlot::L1.byte_offset(),
        })
        .expect("dispatch l0 int refine");

    let out: Vec<f32> = client.read(&pm_scratch.pong).expect("read l0 refine out");
    let mut preserved = 0usize;
    let mut total = 0usize;
    for by in 2..(l1.height - 2) {
        for bx in 2..(l1.width - 2) {
            let idx = (by * l1.width + bx) as usize * 3;
            total += 1;
            if out[idx] == 12.0 && out[idx + 1] == 0.0 {
                preserved += 1;
            }
        }
    }
    let ratio = preserved as f32 / total as f32;
    assert!(
        ratio >= 0.94,
        "flat noisy L0 must preserve >= 94% of chroma-locked (12, 0) vectors, got {:.1}% ({preserved}/{total})",
        ratio * 100.0
    );
}
