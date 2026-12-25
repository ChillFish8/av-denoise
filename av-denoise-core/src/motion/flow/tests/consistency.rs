use super::gaussian_noise;
use crate::engine::align::StorageAlign;
use crate::gpu::WORD_BYTES;
use crate::motion::flow::consistency::run_fb_consistency_and_cut;
use crate::motion::flow::constants::{CENSUS_TAU_MIN, CENSUS_TAU_SCALE, PAIR_FLAG_CUT};
use crate::motion::flow::guide::{ChromaInput, GuideLayout, GuideRing, build_guide_frame};
use crate::motion::flow::params::FlowParams;
use crate::motion::flow::repeat::{
    RepeatScratch,
    STATE_HAS_NON_REPEAT,
    STATE_LAST_NON_REPEAT_SLOT,
    run_repeat_check,
};
use crate::motion::flow::ring::{FlowRing, FlowRingLayout};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::testing::test_gpu_client;

fn textured_dark(width: u32, height: u32, phase: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let fx = x as f32 * 0.27 + phase;
            let fy = y as f32 * 0.21 - phase * 0.7;
            let v = 0.5 + 0.45 * (fx.sin() * fy.cos());
            out[(y * width + x) as usize] = (18.0 + v * 17.0).round().clamp(18.0, 35.0) / 255.0;
        }
    }
    out
}

#[test]
fn fb_confidence_stays_high_across_heavy_grain_and_drops_on_occlusion_and_oob() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 2, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let guides = GuideRing::new(&client, &layout, false).expect("guide ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let repeat_scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    let params = FlowParams::default();
    let (l1_w, _l1_h) = (layout.l1().width, layout.l1().height);
    let flow_stride = ring_layout.flow_stride_words() as usize;

    for (idx, &grain) in [2.0_f32, 6.0, 12.0, 20.0].iter().enumerate() {
        repeat_scratch.reset(&client).expect("reset scratch");
        let n0 = gaussian_noise((width * height) as usize, grain / 255.0, 500 + idx as u32 * 2);
        let n1 = gaussian_noise((width * height) as usize, grain / 255.0, 501 + idx as u32 * 2);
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
            CENSUS_TAU_MIN,
            CENSUS_TAU_SCALE,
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
            false,
            &placeholder,
        )
        .expect("repeat");

        let mut fwd = vec![0.0_f32; flow_stride * 2];
        let mut bwd = vec![0.0_f32; flow_stride * 2];
        // Plant an occluded block (3-px FB mismatch) at (8, 8) and an OOB block at (0, 0).
        let occ_block = (8 * l1_w + 8) as usize;
        fwd[occ_block * 2] = 3.0;
        bwd[occ_block * 2] = 0.0;
        fwd[0] = -40.0;

        client.upload_into(&ring.flow_fwd, &fwd).expect("upload fwd");
        client.upload_into(&ring.flow_bwd, &bwd).expect("upload bwd");

        run_fb_consistency_and_cut(
            &client,
            guides.slot(0),
            guides.slot(1),
            &layout,
            &ring,
            0,
            &repeat_scratch,
            &params,
            false,
            &placeholder,
        )
        .expect("fb consistency");

        let conf_fwd: Vec<f32> = client.read(&ring.conf_fwd).expect("read conf_fwd");
        let consistent = (4 * l1_w + 4) as usize;
        assert!(
            conf_fwd[consistent] >= 0.85,
            "grain {grain}/255 consistent conf_fb must be >= 0.85, got {}",
            conf_fwd[consistent]
        );
        assert!(
            conf_fwd[occ_block] < 0.0,
            "3-px FB mismatch must have conf_fb < 0.0, got {}",
            conf_fwd[occ_block]
        );
        assert_eq!(conf_fwd[0], -1.0, "OOB target must have conf_fb == -1.0");
    }
}

#[test]
fn gross_census_guard_catches_hard_cut_with_zero_flow_and_sets_pair_cut() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 2, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let guides = GuideRing::new(&client, &layout, false).expect("guide ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let repeat_scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    repeat_scratch.reset(&client).expect("reset");
    let params = FlowParams::default();

    // Two unrelated dark textured frames (different spatial frequencies and axes) with accidental
    // F = B = (0, 0).
    let f0_data = textured_dark(width, height, 0.0);
    let mut f1_data = vec![0.0_f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let fx = (width - 1 - x) as f32 * 0.43 + 1.1;
            let fy = (height - 1 - y) as f32 * 0.37 + 0.5;
            let v = 0.5 + 0.45 * (fx.cos() * fy.sin());
            f1_data[(y * width + x) as usize] = (18.0 + v * 17.0).round().clamp(18.0, 35.0) / 255.0;
        }
    }
    let f0 = client.upload(&f0_data).expect("f0");
    let f1 = client.upload(&f1_data).expect("f1");
    build_guide_frame(
        &client,
        &f0,
        0,
        None,
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("g0");
    build_guide_frame(
        &client,
        &f1,
        1,
        Some(0),
        &layout,
        &guides,
        ChromaInput::None,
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
        false,
        &placeholder,
    )
    .expect("repeat");

    let zeros = vec![0.0_f32; ring_layout.flow_stride_words() as usize * 2];
    client.upload_into(&ring.flow_fwd, &zeros).expect("zero fwd");
    client.upload_into(&ring.flow_bwd, &zeros).expect("zero bwd");

    run_fb_consistency_and_cut(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        &ring,
        0,
        &repeat_scratch,
        &params,
        false,
        &placeholder,
    )
    .expect("fb cut");

    let conf_fwd: Vec<f32> = client.read(&ring.conf_fwd).expect("read conf");
    let l1_blocks = (layout.l1().width * layout.l1().height) as usize;
    let demoted = conf_fwd[..l1_blocks].iter().filter(|&&c| c == -1.0).count();
    assert!(
        demoted * 2 >= l1_blocks,
        "gross Census guard must demote hard-cut zero-flow blocks to -1.0 ({demoted}/{l1_blocks})"
    );

    let flags: Vec<u32> = client.read(&ring.flags).expect("read flags");
    assert_eq!(
        flags[0] & PAIR_FLAG_CUT,
        PAIR_FLAG_CUT,
        "PAIR_FLAG_CUT must be set"
    );

    let state: Vec<u32> = client.read(&repeat_scratch.state).expect("read state");
    assert_eq!(
        state[STATE_HAS_NON_REPEAT as usize], 0,
        "scene cut must clear has_non_repeat"
    );
}

#[test]
fn consistent_large_cel_jump_does_not_trigger_false_cut_and_updates_predictor_slot() {
    let client = test_gpu_client();
    let (width, height) = (192u32, 128u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 4, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let guides = GuideRing::new(&client, &layout, false).expect("guide ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let repeat_scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    repeat_scratch.reset(&client).expect("reset");
    let params = FlowParams::default();

    let base = textured_dark(width, height, 0.0);
    let mut shifted = vec![0.0_f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let sx = (x as i32 - 32).clamp(0, width as i32 - 1) as u32;
            shifted[(y * width + x) as usize] = base[(y * width + sx) as usize];
        }
    }

    let f0 = client.upload(&base).expect("f0");
    let f1 = client.upload(&shifted).expect("f1");
    build_guide_frame(
        &client,
        &f0,
        0,
        None,
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("g0");
    build_guide_frame(
        &client,
        &f1,
        1,
        Some(0),
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("g1");

    let pair_slot = 2u32;
    run_repeat_check(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        pair_slot,
        false,
        &ring,
        &repeat_scratch,
        false,
        &placeholder,
    )
    .expect("repeat");

    let flow_stride = ring_layout.flow_stride_words() as usize;
    let l1_blocks = (layout.l1().width * layout.l1().height) as usize;
    let mut fwd = vec![0.0_f32; flow_stride * 4];
    let mut bwd = vec![0.0_f32; flow_stride * 4];
    let base_w = pair_slot as usize * flow_stride;
    for b in 0..l1_blocks {
        fwd[base_w + b * 2] = 32.0;
        bwd[base_w + b * 2] = -32.0;
    }
    client.upload_into(&ring.flow_fwd, &fwd).expect("upload fwd");
    client.upload_into(&ring.flow_bwd, &bwd).expect("upload bwd");

    run_fb_consistency_and_cut(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        &ring,
        pair_slot,
        &repeat_scratch,
        &params,
        false,
        &placeholder,
    )
    .expect("fb cut");

    let flags: Vec<u32> = client.read(&ring.flags).expect("read flags");
    let flag_stride = ring_layout.flags_stride_words() as usize;
    assert_eq!(flags[pair_slot as usize * flag_stride] & PAIR_FLAG_CUT, 0);

    let state: Vec<u32> = client.read(&repeat_scratch.state).expect("read state");
    assert_eq!(state[STATE_HAS_NON_REPEAT as usize], 1);
    assert_eq!(state[STATE_LAST_NON_REPEAT_SLOT as usize], pair_slot);
}
