use super::gaussian_noise;
use crate::engine::align::StorageAlign;
use crate::gpu::WORD_BYTES;
use crate::gpu::shader_index::{
    FLOW_IC_SUBPIXEL,
    FLOW_IC_SUBPIXEL_SUB16_B8,
    FLOW_IC_SUBPIXEL_SUB16_B16,
    FLOW_IC_SUBPIXEL_SUB32_B4,
    FLOW_IC_SUBPIXEL_SUB32_B8,
};
use crate::motion::flow::guide::{ChromaInput, GuideLayout, GuideRing, build_guide_frame};
use crate::motion::flow::params::FlowParams;
use crate::motion::flow::patchmatch::PatchMatchScratch;
use crate::motion::flow::repeat::{RepeatScratch, run_repeat_check};
use crate::motion::flow::ring::{FlowRing, FlowRingLayout};
use crate::motion::flow::subpixel::run_ic_subpixel;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::testing::test_gpu_client;

fn bilinear_shift(plane: &[f32], width: u32, height: u32, dx: f32, dy: f32) -> Vec<f32> {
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
            let v00 = plane[(y0 * width + x0) as usize];
            let v10 = plane[(y0 * width + x1) as usize];
            let v01 = plane[(y1 * width + x0) as usize];
            let v11 = plane[(y1 * width + x1) as usize];
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            out[(y * width + x) as usize] = top + (bot - top) * fy;
        }
    }

    out
}

fn textured_plane(width: u32, height: u32) -> Vec<f32> {
    let mut luma = vec![0.0_f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let fx = x as f32 * 0.25;
            let fy = y as f32 * 0.21;
            let v = 0.5 + 0.25 * fx.sin() * fy.cos() + 0.15 * (fx * 1.9 + fy * 1.3).cos();
            luma[(y * width + x) as usize] = v.clamp(0.0, 1.0);
        }
    }

    luma
}

fn run_ic_case(
    frame0: &[f32],
    frame1: &[f32],
    width: u32,
    height: u32,
    init_fwd: [f32; 2],
    init_bwd: [f32; 2],
) -> (Vec<[f32; 2]>, Vec<f32>) {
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

    let buf0 = client.upload(frame0).expect("upload f0");
    let buf1 = client.upload(frame1).expect("upload f1");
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
        true,
        &ring,
        &repeat_scratch,
        false,
        &placeholder,
    )
    .expect("repeat check");

    let l1_blocks = (layout.l1().width * layout.l1().height) as usize;
    let dir_stride = pm_scratch.dir_stride_words() as usize;
    let mut init_data = vec![0.0_f32; dir_stride * 2];
    for i in 0..l1_blocks {
        init_data[i * 3] = init_fwd[0];
        init_data[i * 3 + 1] = init_fwd[1];
        init_data[dir_stride + i * 3] = init_bwd[0];
        init_data[dir_stride + i * 3 + 1] = init_bwd[1];
    }
    client
        .upload_into(&pm_scratch.ping, &init_data)
        .expect("upload init flows");

    let ic_active = client
        .alloc((l1_blocks * 2) as u64 * WORD_BYTES)
        .expect("alloc ic_active");

    run_ic_subpixel(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        &pm_scratch.ping,
        &pm_scratch.pong,
        &ic_active,
        pm_scratch.dir_stride_words(),
        &repeat_scratch,
        &params,
    )
    .expect("run ic subpixel");

    let out_raw: Vec<f32> = client.read(&pm_scratch.pong).expect("read ic out");
    let active_raw: Vec<f32> = client.read(&ic_active).expect("read ic_active");
    let fwd = (0..l1_blocks)
        .map(|i| [out_raw[i * 3], out_raw[i * 3 + 1]])
        .collect();

    (fwd, active_raw[..l1_blocks].to_vec())
}

#[test]
fn recovers_half_pel_and_quarter_pel_shift_on_textured_and_dark_frames() {
    let (width, height) = (128u32, 128u32);
    let base = textured_plane(width, height);
    let shifted = bilinear_shift(&base, width, height, 2.5, 0.25);
    let (fwd, active) = run_ic_case(&base, &shifted, width, height, [2.0, 0.0], [-2.0, 0.0]);

    let layout = GuideLayout::new(width, height);
    let (l1_w, l1_h) = (layout.l1().width, layout.l1().height);
    let mut errors = Vec::new();
    for by in 4..(l1_h - 4) {
        for bx in 4..(l1_w - 4) {
            let idx = (by * l1_w + bx) as usize;
            assert_eq!(active[idx], 1.0, "textured block must run IC");
            let epe = ((fwd[idx][0] - 2.5).powi(2) + (fwd[idx][1] - 0.25).powi(2)).sqrt();
            errors.push(epe);
        }
    }
    errors.sort_by(|a, b| a.partial_cmp(b).expect("finite EPE"));
    let median_epe = errors[errors.len() / 2];
    assert!(
        median_epe < 0.12,
        "textured median EPE {median_epe:.4} must be < 0.12 px"
    );

    // Dark low-contrast 18..35 / 255 shifted by [2.5, 0.25].
    let dark_base: Vec<f32> = base.iter().map(|&v| (18.0 + v * 17.0) / 255.0).collect();
    let dark_shifted = bilinear_shift(&dark_base, width, height, 2.5, 0.25);
    let (dark_fwd, _) = run_ic_case(&dark_base, &dark_shifted, width, height, [2.0, 0.0], [-2.0, 0.0]);
    let mut dark_errors = Vec::new();
    for by in 4..(l1_h - 4) {
        for bx in 4..(l1_w - 4) {
            let idx = (by * l1_w + bx) as usize;
            let epe = ((dark_fwd[idx][0] - 2.5).powi(2) + (dark_fwd[idx][1] - 0.25).powi(2)).sqrt();
            dark_errors.push(epe);
        }
    }
    dark_errors.sort_by(|a, b| a.partial_cmp(b).expect("finite dark EPE"));
    let dark_median = dark_errors[dark_errors.len() / 2];
    assert!(
        dark_median < 0.20,
        "dark low-contrast median EPE {dark_median:.4} must be < 0.20 px"
    );
}

#[test]
fn skips_ic_on_flat_grainy_blocks_with_zero_noise_chasing() {
    let (width, height) = (128u32, 128u32);
    for (idx, &grain) in [6.0_f32, 12.0, 20.0].iter().enumerate() {
        let n0 = gaussian_noise((width * height) as usize, grain / 255.0, 300 + idx as u32 * 2);
        let n1 = gaussian_noise((width * height) as usize, grain / 255.0, 301 + idx as u32 * 2);
        let f0: Vec<f32> = n0.into_iter().map(|n| (0.5 + n).clamp(0.0, 1.0)).collect();
        let f1: Vec<f32> = n1.into_iter().map(|n| (0.5 + n).clamp(0.0, 1.0)).collect();
        let (fwd, active) = run_ic_case(&f0, &f1, width, height, [0.0, 0.0], [0.0, 0.0]);

        let skipped = active.iter().filter(|&&a| a == 0.0).count();
        let ratio = skipped as f32 / active.len() as f32;
        assert!(
            ratio >= 0.95,
            "grain {grain}/255: expected >= 95% IC-skipped flat blocks, got {:.1}%",
            ratio * 100.0
        );
        for (mv, &act) in fwd.iter().zip(&active) {
            if act == 0.0 {
                assert_eq!(*mv, [0.0, 0.0], "skipped block must keep exact (0, 0)");
            }
        }
    }
}

#[test]
fn aperture_projection_prevents_parallel_drift_along_1d_anime_line() {
    let (width, height) = (128u32, 128u32);
    let mut line0 = vec![0.75_f32; (width * height) as usize];
    // Four well-separated vertical 1-px ink lines (> 16 px apart so each IC patch sees a pure 1D
    // vertical edge) covering > 25% of 16x16 blocks so Stage 1 does not mark the frame as a repeat.
    for y in 0..height {
        for &line_x in &[20u32, 48, 76, 104] {
            line0[(y * width + line_x) as usize] = 0.08;
        }
    }
    let line1 = bilinear_shift(&line0, width, height, 0.5, 0.0);
    let (fwd, active) = run_ic_case(&line0, &line1, width, height, [0.0, 0.0], [0.0, 0.0]);

    let layout = GuideLayout::new(width, height);
    let l1_w = layout.l1().width;
    let l1_h = layout.l1().height;
    let seam_bx = 48 / 4;
    let mut checked = 0usize;
    for by in 4..(l1_h - 4) {
        let idx = (by * l1_w + seam_bx) as usize;
        assert_eq!(active[idx], 1.0, "1-px ink line must pass Census structure gate");
        assert!(
            (fwd[idx][0] - 0.5).abs() <= 0.1,
            "1D vertical line vx={} must converge to +0.5 ± 0.1",
            fwd[idx][0]
        );
        assert!(
            fwd[idx][1].abs() < 0.05,
            "1D vertical line vy={} must have < 0.05 parallel drift",
            fwd[idx][1]
        );
        checked += 1;
    }
    assert!(checked > 0);
}

#[test]
fn ic_subpixel_shader_entries_exist_with_expected_geometry_and_bindings() {
    let entries = [
        (&FLOW_IC_SUBPIXEL, [64, 1, 1], None),
        (&FLOW_IC_SUBPIXEL_SUB32_B4, [128, 1, 1], Some(32)),
        (&FLOW_IC_SUBPIXEL_SUB32_B8, [256, 1, 1], Some(32)),
        (&FLOW_IC_SUBPIXEL_SUB16_B8, [128, 1, 1], Some(16)),
        (&FLOW_IC_SUBPIXEL_SUB16_B16, [256, 1, 1], Some(16)),
    ];

    for (kernel, expected_workgroup, expected_subgroup_size) in entries {
        assert_eq!(
            kernel.binding_slots(),
            9,
            "{} must bind 9 storage buffers",
            kernel.name
        );
        assert_eq!(
            kernel.push_bytes, 32,
            "{} must take 32-byte push constants",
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
