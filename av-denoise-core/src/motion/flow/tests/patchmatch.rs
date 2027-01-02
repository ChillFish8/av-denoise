use super::{gaussian_noise, gently_shaded_wall, rich_still};
use crate::SampleFormat;
use crate::engine::align::StorageAlign;
use crate::gpu::shader_index::{
    FLOW_PM_INIT_COARSE,
    FLOW_PM_INIT_COARSE_CHROMA,
    FLOW_PM_INIT_LEVEL,
    FLOW_PM_INIT_LEVEL_CHROMA,
    FLOW_PM_L0_INT_REFINE,
    FLOW_PM_L0_INT_REFINE_SUB16_B8,
    FLOW_PM_L0_INT_REFINE_SUB32_B4,
    FLOW_PM_L0_INT_REFINE_SUB32_B8,
    FLOW_PM_L0_INT_REFINE_SUB64_B4,
    FLOW_PM_L0_INT_REFINE_WG8X8_TILED,
    FLOW_PM_PROPAGATE,
    FLOW_PM_PROPAGATE_8X8,
    FLOW_PM_PROPAGATE_8X8_CHROMA,
    FLOW_PM_PROPAGATE_32X8,
    FLOW_PM_PROPAGATE_32X8_CHROMA,
    FLOW_PM_PROPAGATE_CHROMA,
    FLOW_PM_REFINE,
    FLOW_PM_REFINE_CHROMA,
};
use crate::gpu::{IndirectLaunch, WORD_BYTES};
use crate::motion::chroma_map::Subsampling;
use crate::motion::flow::guide::{ChromaInput, GuideLayout, GuideRing, build_guide_frame};
use crate::motion::flow::params::FlowParams;
use crate::motion::flow::patchmatch::{PatchMatchScratch, run_patchmatch};
use crate::motion::flow::repeat::{RepeatScratch, run_repeat_check};
use crate::motion::flow::ring::{FlowRing, FlowRingLayout};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::harness::Still;
use crate::testing::test_gpu_client;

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

    let raw: Vec<f32> = client.read(&out_buf.xy).expect("read pm output");
    let l1_blocks = (layout.l1().width * layout.l1().height) as usize;
    let dir_stride = pm_scratch.dir_stride_words() as usize;
    let fwd: Vec<[f32; 2]> = (0..l1_blocks).map(|i| [raw[i * 2], raw[i * 2 + 1]]).collect();
    let bwd: Vec<[f32; 2]> = (0..l1_blocks)
        .map(|i| [raw[dir_stride + i * 2], raw[dir_stride + i * 2 + 1]])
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
        seed_l1[b * 2] = 3.0;
        seed_l1[b * 2 + 1] = 0.0;
        seed_l1[dir_stride + b * 2] = -3.0;
        seed_l1[dir_stride + b * 2 + 1] = 0.0;
    }
    client
        .upload_into(&pm_scratch.ping.xy, &seed_l1)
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
        pm_scratch.ping.xy.whole(),
        pm_scratch.pong.xy.whole(),
        guides.slot(0).pyramid_sigma.whole(),
        guides.slot(1).pyramid_sigma.whole(),
        pm_scratch.pong.cost.whole(),
    ];
    client
        .dispatch_indirect(&IndirectLaunch {
            kernel: &FLOW_PM_L0_INT_REFINE,
            spec: &[],
            push: bytemuck::bytes_of(&push),
            bindings: &bindings,
            indirect: &repeat_scratch.indirect,
            indirect_offset: crate::motion::flow::repeat::IndirectSlot::L0Refine.byte_offset(),
        })
        .expect("dispatch l0 int refine");

    let out: Vec<f32> = client.read(&pm_scratch.pong.xy).expect("read l0 refine out");
    let mut preserved = 0usize;
    let mut total = 0usize;
    for by in 2..(l1.height - 2) {
        for bx in 2..(l1.width - 2) {
            let idx = (by * l1.width + bx) as usize * 2;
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

#[test]
fn l0_refine_shader_entries_exist_with_expected_geometry_and_bindings() {
    let entries = [
        (&FLOW_PM_L0_INT_REFINE, [16, 16, 1], None),
        (&FLOW_PM_L0_INT_REFINE_WG8X8_TILED, [8, 8, 1], None),
        (&FLOW_PM_L0_INT_REFINE_SUB32_B4, [128, 1, 1], Some(32)),
        (&FLOW_PM_L0_INT_REFINE_SUB32_B8, [256, 1, 1], Some(32)),
        (&FLOW_PM_L0_INT_REFINE_SUB16_B8, [128, 1, 1], Some(16)),
        (&FLOW_PM_L0_INT_REFINE_SUB64_B4, [256, 1, 1], Some(64)),
    ];

    for (kernel, expected_workgroup, expected_subgroup_size) in entries {
        assert_eq!(
            kernel.binding_slots(),
            7,
            "{} must bind 7 storage buffers",
            kernel.name
        );
        assert_eq!(
            kernel.push_bytes, 20,
            "{} must take 20-byte push constants",
            kernel.name
        );
        assert_eq!(
            kernel.workgroup, expected_workgroup,
            "{} workgroup mismatch",
            kernel.name
        );

        #[cfg(feature = "vulkan")]
        assert_eq!(
            kernel.subgroup_size, expected_subgroup_size,
            "{} subgroup size mismatch",
            kernel.name
        );

        #[cfg(not(feature = "vulkan"))]
        let _ = expected_subgroup_size;
    }
}

#[test]
fn patchmatch_chroma_and_shape_entries_have_exact_binding_slots_and_luma_slm() {
    let entries = [
        (&FLOW_PM_INIT_COARSE, 10u32, [16, 16, 1]),
        (&FLOW_PM_INIT_COARSE_CHROMA, 10, [16, 16, 1]),
        (&FLOW_PM_INIT_LEVEL, 9, [16, 16, 1]),
        (&FLOW_PM_INIT_LEVEL_CHROMA, 9, [16, 16, 1]),
        (&FLOW_PM_REFINE, 8, [16, 16, 1]),
        (&FLOW_PM_REFINE_CHROMA, 10, [16, 16, 1]),
        (&FLOW_PM_PROPAGATE, 8, [16, 16, 1]),
        (&FLOW_PM_PROPAGATE_CHROMA, 10, [16, 16, 1]),
        (&FLOW_PM_PROPAGATE_32X8, 8, [32, 8, 1]),
        (&FLOW_PM_PROPAGATE_32X8_CHROMA, 10, [32, 8, 1]),
        (&FLOW_PM_PROPAGATE_8X8, 8, [8, 8, 1]),
        (&FLOW_PM_PROPAGATE_8X8_CHROMA, 10, [8, 8, 1]),
    ];

    for (kernel, expected_slots, expected_workgroup) in entries {
        assert_eq!(
            kernel.binding_slots(),
            expected_slots,
            "{} must bind {expected_slots} storage buffers",
            kernel.name
        );
        assert_eq!(
            kernel.workgroup, expected_workgroup,
            "{} workgroup mismatch",
            kernel.name
        );

        #[cfg(feature = "vulkan")]
        assert_eq!(
            kernel.subgroup_size, None,
            "{} must not pin a subgroup size",
            kernel.name
        );
    }

    // Exercise both luma-only (6-binding) and chroma-assisted (8-binding) PatchMatch dispatches.
    let (width, height) = (192u32, 128u32);
    let still = rich_still(width, height);
    let frame1 = shift_plane(&still, 12, -4);
    let (fwd_luma, _) = run_pair_pm(&still.luma, &frame1, width, height, 1);

    let client = test_gpu_client();
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 2, align);
    let ring = FlowRing::new(&client, ring_layout).expect("flow ring");
    let guides = GuideRing::new(&client, &layout, true).expect("chroma guide ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let repeat_scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    repeat_scratch.reset(&client).expect("reset scratch");
    let pm_scratch = PatchMatchScratch::new(&client, &layout).expect("pm scratch");
    let params = FlowParams::default();

    let buf0 = client.upload(&still.luma).expect("upload frame0");
    let buf1 = client.upload(&frame1).expect("upload frame1");
    let cb0_host: Vec<f32> = still.luma.iter().map(|&v| 0.25 + 0.5 * v).collect();
    let cr0_host: Vec<f32> = still.luma.iter().map(|&v| 0.75 - 0.5 * v).collect();
    let cb1_host: Vec<f32> = frame1.iter().map(|&v| 0.25 + 0.5 * v).collect();
    let cr1_host: Vec<f32> = frame1.iter().map(|&v| 0.75 - 0.5 * v).collect();
    let cb0 = client.upload(&cb0_host).expect("upload cb0");
    let cr0 = client.upload(&cr0_host).expect("upload cr0");
    let cb1 = client.upload(&cb1_host).expect("upload cb1");
    let cr1 = client.upload(&cr1_host).expect("upload cr1");

    build_guide_frame(
        &client,
        &buf0,
        0,
        None,
        &layout,
        &guides,
        ChromaInput::Planes {
            cb: &cb0,
            cr: &cr0,
            format: SampleFormat::F32,
            subsampling: Subsampling {
                shift_x: 0,
                shift_y: 0,
            },
        },
        &placeholder,
        params.census_tau_min,
        params.census_tau_scale,
    )
    .expect("guide 0 chroma");
    build_guide_frame(
        &client,
        &buf1,
        1,
        Some(0),
        &layout,
        &guides,
        ChromaInput::Planes {
            cb: &cb1,
            cr: &cr1,
            format: SampleFormat::F32,
            subsampling: Subsampling {
                shift_x: 0,
                shift_y: 0,
            },
        },
        &placeholder,
        params.census_tau_min,
        params.census_tau_scale,
    )
    .expect("guide 1 chroma");

    run_repeat_check(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        0,
        false,
        &ring,
        &repeat_scratch,
        true,
        &placeholder,
    )
    .expect("repeat check chroma");

    let out_buf = run_patchmatch(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        &ring,
        &repeat_scratch,
        &pm_scratch,
        1,
        &params,
        true,
        &placeholder,
    )
    .expect("run patchmatch chroma");

    let raw: Vec<f32> = client.read(&out_buf.xy).expect("read chroma pm output");
    let (l1_w, l1_h) = (layout.l1().width, layout.l1().height);
    let mut luma_good = 0usize;
    let mut chroma_good = 0usize;
    let mut total = 0usize;
    for by in 4..(l1_h - 4) {
        for bx in 6..(l1_w - 6) {
            let idx = (by * l1_w + bx) as usize;
            total += 1;
            if (fwd_luma[idx][0] - 12.0).abs() <= 1.0 && (fwd_luma[idx][1] - -4.0).abs() <= 1.0 {
                luma_good += 1;
            }

            let cvx = raw[idx * 2];
            let cvy = raw[idx * 2 + 1];
            if (cvx - 12.0).abs() <= 1.0 && (cvy - -4.0).abs() <= 1.0 {
                chroma_good += 1;
            }
        }
    }

    assert!(
        luma_good as f32 / total as f32 >= 0.95,
        "luma PatchMatch accuracy {:.1}% < 95%",
        100.0 * luma_good as f32 / total as f32
    );
    assert!(
        chroma_good as f32 / total as f32 >= 0.95,
        "chroma PatchMatch accuracy {:.1}% < 95%",
        100.0 * chroma_good as f32 / total as f32
    );
}

#[test]
fn patchmatch_and_l0_stay_anchored_on_moderate_grain_static_wall() {
    let (width, height) = (256_u32, 192_u32);
    let sigma = 3.5 / 255.0;
    let layout = GuideLayout::new(width, height);
    let (l1_w, l1_h) = (layout.l1().width, layout.l1().height);

    let cases: [(&str, Vec<f32>, f32, f32, u32); 2] = [
        (
            "flat mid-gray 0.50",
            vec![0.50_f32; (width * height) as usize],
            0.05,
            0.01,
            700,
        ),
        (
            "gently shaded wall",
            gently_shaded_wall(width, height),
            0.15,
            0.03,
            710,
        ),
    ];

    for (label, base, max_mean_mag, max_gt_half, seed) in cases {
        let noise0 = gaussian_noise((width * height) as usize, sigma, seed);
        let noise1 = gaussian_noise((width * height) as usize, sigma, seed + 1);
        let frame0: Vec<f32> = base
            .iter()
            .zip(noise0)
            .map(|(&pixel, noise)| (pixel + noise).clamp(0.0, 1.0))
            .collect();
        let frame1: Vec<f32> = base
            .iter()
            .zip(noise1)
            .map(|(&pixel, noise)| (pixel + noise).clamp(0.0, 1.0))
            .collect();
        let (fwd, _) = run_pair_pm(&frame0, &frame1, width, height, 1);

        let mut mag_sum = 0.0_f32;
        let mut gt_half = 0_usize;
        let mut total = 0_usize;
        for by in 3..(l1_h - 3) {
            for bx in 3..(l1_w - 3) {
                let idx = (by * l1_w + bx) as usize;
                let mag = fwd[idx][0].hypot(fwd[idx][1]);
                mag_sum += mag;
                if mag > 0.5 {
                    gt_half += 1;
                }
                total += 1;
            }
        }

        let mean_mag = mag_sum / total as f32;
        let gt_half_share = gt_half as f32 / total as f32;
        assert!(
            mean_mag < max_mean_mag,
            "{label}: Stage 2 mean|mv| = {mean_mag:.4} >= {max_mean_mag}"
        );
        assert!(
            gt_half_share < max_gt_half,
            "{label}: Stage 2 >0.5 px share = {:.2}% >= {:.1}%",
            gt_half_share * 100.0,
            max_gt_half * 100.0
        );
    }
}
