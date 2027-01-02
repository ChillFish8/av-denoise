use super::pack_native_chroma;
use crate::SampleFormat;
use crate::engine::align::StorageAlign;
use crate::gpu::WORD_BYTES;
use crate::motion::chroma_map::Subsampling;
use crate::motion::flow::constants::{CENSUS_TAU_MIN, CENSUS_TAU_SCALE};
use crate::motion::flow::guide::{ChromaInput, GuideLayout, GuideRing, build_guide_frame};
use crate::motion::flow::patchmatch::PatchMatchScratch;
use crate::motion::flow::repeat::{RepeatScratch, run_repeat_check};
use crate::motion::flow::ring::{FlowRing, FlowRingLayout};
use crate::motion::flow::smooth::run_edge_aware_smooth;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::testing::test_gpu_client;

#[test]
fn smooth_diffuses_edge_subpixel_into_flat_interior_and_snaps_to_cel_boundary() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 64u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 2, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let guides = GuideRing::new(&client, &layout, false).expect("guide ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let repeat_scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    repeat_scratch.reset(&client).expect("reset scratch");
    let pm_scratch = PatchMatchScratch::new(&client, &layout).expect("pm scratch");

    // Left half (`x < 64`): flat bright cel (`0.75`). Right half (`x >= 64`): distinct dark bg (`0.20`).
    let mut frame0 = vec![0.20_f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..64 {
            frame0[(y * width + x) as usize] = 0.75;
        }
    }
    let frame1: Vec<f32> = frame0.iter().map(|&v| (v * 0.8 + 0.05).clamp(0.0, 1.0)).collect();
    let buf0 = client.upload(&frame0).expect("upload f0");
    let buf1 = client.upload(&frame1).expect("upload f1");
    build_guide_frame(
        &client,
        &buf0,
        0,
        None,
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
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
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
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

    let (l1_w, l1_h) = (layout.l1().width, layout.l1().height);
    let l1_blocks = (l1_w * l1_h) as usize;
    let dir_stride = pm_scratch.dir_stride_words() as usize;
    let mut in_flows = vec![0.0_f32; dir_stride * 2];
    let mut ic_active = vec![0.0_f32; l1_blocks * 2];
    let seam_bx = 64 / 4; // 16

    for by in 0..l1_h {
        for bx in 0..l1_w {
            let block = (by * l1_w + bx) as usize;
            if bx == seam_bx - 1 {
                // Edge-anchored sub-pixel MV `(2.5, 0.0)` with `ic_active = 1`.
                in_flows[block * 2] = 2.5;
                in_flows[block * 2 + 1] = 0.0;
                ic_active[block] = 1.0;
            } else if bx < seam_bx - 1 {
                // Flat cel interior `(2.0, 0.0)` with `ic_active = 0`.
                in_flows[block * 2] = 2.0;
                in_flows[block * 2 + 1] = 0.0;
            } else {
                // Distinct-luma background `(0.0, 0.0)`.
                in_flows[block * 2] = 0.0;
                in_flows[block * 2 + 1] = 0.0;
            }
        }
    }

    // Plant a single-block outlier `(30.0, -30.0)` inside the flat cel interior.
    let outlier_block = (8 * l1_w + 6) as usize;
    in_flows[outlier_block * 2] = 30.0;
    in_flows[outlier_block * 2 + 1] = -30.0;

    client
        .upload_into(&pm_scratch.ping.xy, &in_flows)
        .expect("upload flows");
    let ic_buf = client.upload(&ic_active).expect("upload ic_active");

    run_edge_aware_smooth(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        &pm_scratch.ping.xy,
        &ic_buf,
        pm_scratch.dir_stride_words(),
        true,
        &ring,
        0,
        &repeat_scratch,
        false,
        &placeholder,
    )
    .expect("run edge aware smooth");

    let out_fwd: Vec<f32> = client.read(&ring.flow_fwd).expect("read smoothed fwd");

    // Adjacent flat interior block (`bx = seam_bx - 2`) should adopt sub-pixel boost toward 2.5.
    let near_interior = (8 * l1_w + (seam_bx - 2)) as usize;
    let near_vx = out_fwd[near_interior * 2];
    assert!(
        near_vx > 2.20 && near_vx <= 2.51,
        "flat interior adjacent to IC edge must diffuse toward 2.5, got {near_vx}"
    );

    // Background block across the cel boundary (`bx = seam_bx`) must stay ~0.0 (no bleeding).
    let bg_block = (8 * l1_w + seam_bx) as usize;
    let bg_vx = out_fwd[bg_block * 2];
    assert!(
        bg_vx.abs() < 0.05,
        "background across cel boundary must stay near 0.0, got {bg_vx}"
    );

    // Single-block outlier `(30, -30)` must be wiped out to ~`(2.0, 0.0)`.
    let out_vx = out_fwd[outlier_block * 2];
    let out_vy = out_fwd[outlier_block * 2 + 1];
    assert!(
        (out_vx - 2.0).abs() < 0.1 && out_vy.abs() < 0.1,
        "single-block outlier must be rejected, got ({out_vx}, {out_vy})"
    );
}

#[test]
fn smooth_preserves_thin_isoluminant_chroma_line_and_stops_at_chroma_edge() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 64u32);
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

    let sub = Subsampling {
        shift_x: 0,
        shift_y: 0,
    };
    let flat_luma = client
        .upload(&vec![0.5_f32; (width * height) as usize])
        .expect("flat luma");

    let make_line = |line_x: u32| -> (Vec<f32>, Vec<f32>) {
        let mut cb = vec![0.5_f32; (width * height) as usize];
        let mut cr = vec![0.5_f32; (width * height) as usize];
        for y in 0..height {
            for x in line_x..(line_x + 4).min(width) {
                let idx = (y * width + x) as usize;
                cb[idx] = 0.75;
                cr[idx] = 0.25;
            }
        }

        (cb, cr)
    };

    let (cb0, cr0) = make_line(48);
    let (cb1, cr1) = make_line(60);
    let cb0_buf = client
        .upload(&pack_native_chroma(&cb0, SampleFormat::U8))
        .expect("cb0");
    let cr0_buf = client
        .upload(&pack_native_chroma(&cr0, SampleFormat::U8))
        .expect("cr0");
    let cb1_buf = client
        .upload(&pack_native_chroma(&cb1, SampleFormat::U8))
        .expect("cb1");
    let cr1_buf = client
        .upload(&pack_native_chroma(&cr1, SampleFormat::U8))
        .expect("cr1");

    build_guide_frame(
        &client,
        &flat_luma,
        0,
        None,
        &layout,
        &guides,
        ChromaInput::Planes {
            cb: &cb0_buf,
            cr: &cr0_buf,
            format: SampleFormat::U8,
            subsampling: sub,
        },
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("g0");
    build_guide_frame(
        &client,
        &flat_luma,
        1,
        Some(0),
        &layout,
        &guides,
        ChromaInput::Planes {
            cb: &cb1_buf,
            cr: &cr1_buf,
            format: SampleFormat::U8,
            subsampling: sub,
        },
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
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
        true,
        &placeholder,
    )
    .expect("repeat");

    let (l1_w, l1_h) = (layout.l1().width, layout.l1().height);
    let l1_blocks = (l1_w * l1_h) as usize;
    let dir_stride = pm_scratch.dir_stride_words() as usize;
    let mut in_flows = vec![0.0_f32; dir_stride * 2];
    let ic_active = vec![0.0_f32; l1_blocks * 2];
    let line_bx = 48 / 4; // 12 (1 block wide)

    for by in 0..l1_h {
        let block = (by * l1_w + line_bx) as usize;
        in_flows[block * 2] = 12.0;
        in_flows[block * 2 + 1] = 0.0;
    }

    // Plant a single-block outlier on the thin line at by = 8.
    let outlier_block = (8 * l1_w + line_bx) as usize;
    in_flows[outlier_block * 2] = 30.0;
    in_flows[outlier_block * 2 + 1] = -30.0;

    client
        .upload_into(&pm_scratch.ping.xy, &in_flows)
        .expect("upload flows");
    let ic_buf = client.upload(&ic_active).expect("upload ic");

    run_edge_aware_smooth(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        &pm_scratch.ping.xy,
        &ic_buf,
        pm_scratch.dir_stride_words(),
        false,
        &ring,
        0,
        &repeat_scratch,
        true,
        &placeholder,
    )
    .expect("run chroma smooth");

    let out_fwd: Vec<f32> = client.read(&ring.flow_fwd).expect("read out_fwd");

    // Thin 1-block chroma line interior must survive median9 protection.
    let line_interior = (4 * l1_w + line_bx) as usize;
    assert!(
        out_fwd[line_interior * 2] >= 11.0,
        "thin isoluminant chroma line must preserve vx >= 11.0, got {}",
        out_fwd[line_interior * 2]
    );

    // Adjacent static background across the chroma edge must not bleed.
    let bg_left = (4 * l1_w + line_bx - 1) as usize;
    let bg_right = (4 * l1_w + line_bx + 1) as usize;
    assert!(
        out_fwd[bg_left * 2].abs() < 0.1 && out_fwd[bg_right * 2].abs() < 0.1,
        "static background across chroma edge must stay < 0.1, got ({}, {})",
        out_fwd[bg_left * 2],
        out_fwd[bg_right * 2]
    );

    // Planted single-block outlier on the thin line must be rejected back toward (12, 0).
    let out_vx = out_fwd[outlier_block * 2];
    let out_vy = out_fwd[outlier_block * 2 + 1];
    assert!(
        (out_vx - 12.0).abs() < 0.5 && out_vy.abs() < 0.5,
        "outlier on thin chroma line must be rejected toward (12, 0), got ({out_vx}, {out_vy})"
    );
}
