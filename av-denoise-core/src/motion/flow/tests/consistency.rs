use super::{gaussian_noise, pack_native_chroma};
use crate::SampleFormat;
use crate::engine::align::StorageAlign;
use crate::gpu::WORD_BYTES;
use crate::motion::chroma_map::Subsampling;
use crate::motion::flow::consistency::run_fb_consistency_and_cut;
use crate::motion::flow::constants::{CENSUS_TAU_MIN, CENSUS_TAU_SCALE, PAIR_FLAG_CUT};
use crate::motion::flow::guide::{ChromaInput, GuideLayout, GuideRing, build_guide_frame};
use crate::motion::flow::params::FlowParams;
use crate::motion::flow::repeat::{
    RepeatScratch,
    STATE_CUT_COUNTERS,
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

#[test]
fn isoluminant_chroma_hard_cut_with_zero_flow_sets_pair_cut() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 2, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let guides = GuideRing::new(&client, &layout, true).expect("chroma guide ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let repeat_scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    repeat_scratch.reset(&client).expect("reset");
    let params = FlowParams::default();

    let sub = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };
    let cw = width / 2;
    let ch = height / 2;
    let flat_luma = client
        .upload(&vec![0.5_f32; (width * height) as usize])
        .expect("flat luma");

    let mut cb0 = vec![0.5_f32; (cw * ch) as usize];
    let mut cr0 = vec![0.5_f32; (cw * ch) as usize];
    let mut cb1 = vec![0.5_f32; (cw * ch) as usize];
    let mut cr1 = vec![0.5_f32; (cw * ch) as usize];
    for y in 0..ch {
        for x in 0..cw {
            let idx = (y * cw + x) as usize;
            let pat0 = if ((x / 4) + (y / 4)) % 2 == 0 { 0.25 } else { -0.25 };
            cb0[idx] = 0.5 + pat0;
            cr0[idx] = 0.5 - pat0;

            let wave = (x as f32 * 0.55).sin() * (y as f32 * 0.41).cos();
            cb1[idx] = (0.5 + 0.30 * wave).clamp(0.0, 1.0);
            cr1[idx] = (0.5 + 0.30 * (x as f32 * 0.37 - y as f32 * 0.53).cos()).clamp(0.0, 1.0);
        }
    }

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
        true,
        &placeholder,
    )
    .expect("fb cut chroma");

    let conf_fwd: Vec<f32> = client.read(&ring.conf_fwd).expect("read conf");
    let l1_blocks = (layout.l1().width * layout.l1().height) as usize;
    let demoted = conf_fwd[..l1_blocks].iter().filter(|&&c| c == -1.0).count();
    assert!(
        demoted * 2 >= l1_blocks,
        "isoluminant chroma hard cut must demote >= 50% of blocks to -1.0 ({demoted}/{l1_blocks})"
    );

    let flags: Vec<u32> = client.read(&ring.flags).expect("read flags");
    assert_eq!(
        flags[0] & PAIR_FLAG_CUT,
        PAIR_FLAG_CUT,
        "isoluminant chroma hard cut must set PAIR_FLAG_CUT"
    );
}

#[test]
fn negative_fb_conf_with_photometric_mismatch_demotes_to_hard_occlusion() {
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
    repeat_scratch.reset(&client).expect("reset scratch");
    let params = FlowParams::default();
    let l1_width = layout.l1().width;
    let flow_stride = ring_layout.flow_stride_words() as usize;

    // 48-px horizontal period so a +24-px (+6 L1 block) shift negates the AC patch.
    // Add light independent noise so `run_repeat_check` does not short-circuit as a repeat frame.
    let tex_noise0 = gaussian_noise((width * height) as usize, 2.0 / 255.0, 801);
    let tex_noise1 = gaussian_noise((width * height) as usize, 2.0 / 255.0, 802);
    let mut textured0 = vec![0.0_f32; (width * height) as usize];
    let mut textured1 = vec![0.0_f32; (width * height) as usize];
    for row in 0..height {
        for col in 0..width {
            let idx = (row * width + col) as usize;
            let sin_x = (col as f32 * std::f32::consts::TAU / 48.0).sin();
            let cos_y = (row as f32 * std::f32::consts::TAU / 32.0).cos();
            let value = 0.5 + 0.35 * sin_x * (0.6 + 0.4 * cos_y);
            textured0[idx] = (value + tex_noise0[idx]).clamp(0.0, 1.0);
            textured1[idx] = (value + tex_noise1[idx]).clamp(0.0, 1.0);
        }
    }

    let tex_f0 = client.upload(&textured0).expect("tex_f0");
    let tex_f1 = client.upload(&textured1).expect("tex_f1");
    build_guide_frame(
        &client,
        &tex_f0,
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
        &tex_f1,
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
    let fwd_block = (10 * l1_width + 10) as usize;
    let bwd_block = (10 * l1_width + 12) as usize;
    fwd[fwd_block * 2] = 24.0;
    bwd[bwd_block * 2] = 24.0;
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
    .expect("fb consistency textured");

    let conf_fwd: Vec<f32> = client.read(&ring.conf_fwd).expect("read conf_fwd");
    let conf_bwd: Vec<f32> = client.read(&ring.conf_bwd).expect("read conf_bwd");
    let flags: Vec<u32> = client.read(&ring.flags).expect("read flags");
    assert_eq!(
        conf_fwd[fwd_block], -1.0,
        "negative-FB forward block with photometric mismatch must demote to -1.0"
    );
    assert_eq!(
        conf_bwd[bwd_block], -1.0,
        "negative-FB backward block with photometric mismatch must demote to -1.0"
    );
    assert_eq!(
        flags[0] & PAIR_FLAG_CUT,
        0,
        "isolated demoted blocks must not trigger PAIR_FLAG_CUT"
    );

    // Untextured noisy flat wall: negative FB conf must NOT demote to -1.0.
    repeat_scratch.reset(&client).expect("reset scratch");
    let noise0 = gaussian_noise((width * height) as usize, 4.0 / 255.0, 901);
    let noise1 = gaussian_noise((width * height) as usize, 4.0 / 255.0, 902);
    let flat0: Vec<f32> = noise0.into_iter().map(|n| (0.5 + n).clamp(0.0, 1.0)).collect();
    let flat1: Vec<f32> = noise1.into_iter().map(|n| (0.5 + n).clamp(0.0, 1.0)).collect();
    let flat_f0 = client.upload(&flat0).expect("flat_f0");
    let flat_f1 = client.upload(&flat1).expect("flat_f1");
    build_guide_frame(
        &client,
        &flat_f0,
        0,
        None,
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("flat g0");
    build_guide_frame(
        &client,
        &flat_f1,
        1,
        Some(0),
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("flat g1");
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
    .expect("flat repeat");

    let mut flat_fwd = vec![0.0_f32; flow_stride * 2];
    let flat_bwd = vec![0.0_f32; flow_stride * 2];
    flat_fwd[fwd_block * 2] = 24.0;
    client
        .upload_into(&ring.flow_fwd, &flat_fwd)
        .expect("upload flat fwd");
    client
        .upload_into(&ring.flow_bwd, &flat_bwd)
        .expect("upload flat bwd");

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
    .expect("fb consistency flat");

    let flat_conf_fwd: Vec<f32> = client.read(&ring.conf_fwd).expect("read flat conf_fwd");
    assert!(
        flat_conf_fwd[fwd_block] > -0.99 && flat_conf_fwd[fwd_block] < 0.0,
        "noisy flat wall negative-FB block must stay above -0.99 and below 0.0, got {}",
        flat_conf_fwd[fwd_block]
    );
}

#[test]
fn odd_dimension_cut_counters_exclude_oob_lanes_and_backward_dir() {
    let client = test_gpu_client();
    let (width, height) = (333u32, 217u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 2, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let repeat_scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    let params = FlowParams::default();

    let l1_width = layout.l1().width;
    let l1_height = layout.l1().height;
    let l1_blocks = l1_width * l1_height;
    assert_ne!(l1_width % 16, 0, "test expects non-multiple-of-16 l1 width");
    assert_ne!(l1_height % 16, 0, "test expects non-multiple-of-16 l1 height");

    let flow_stride = ring_layout.flow_stride_words() as usize;
    let noise0 = gaussian_noise((width * height) as usize, 2.0 / 255.0, 1101);
    let noise1 = gaussian_noise((width * height) as usize, 2.0 / 255.0, 1102);
    let mut frame0 = vec![0.0_f32; (width * height) as usize];
    let mut frame1 = vec![0.0_f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            let base = if x < width / 2 {
                let sx = (x as f32 * 0.29).sin();
                let cy = (y as f32 * 0.23).cos();
                0.5 + 0.30 * sx * cy
            } else {
                0.45
            };
            frame0[idx] = (base + noise0[idx]).clamp(0.0, 1.0);
            frame1[idx] = (base + noise1[idx]).clamp(0.0, 1.0);
        }
    }

    let sub = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let mut cb0 = vec![0.5_f32; (cw * ch) as usize];
    let mut cr0 = vec![0.5_f32; (cw * ch) as usize];
    for y in 0..ch {
        for x in 0..cw {
            let idx = (y * cw + x) as usize;
            let wave = (x as f32 * 0.31).sin() * (y as f32 * 0.27).cos();
            cb0[idx] = (0.5 + 0.25 * wave).clamp(0.0, 1.0);
            cr0[idx] = (0.5 - 0.25 * wave).clamp(0.0, 1.0);
        }
    }

    let f0_buf = client.upload(&frame0).expect("f0");
    let f1_buf = client.upload(&frame1).expect("f1");
    let cb_buf = client
        .upload(&pack_native_chroma(&cb0, SampleFormat::U8))
        .expect("cb");
    let cr_buf = client
        .upload(&pack_native_chroma(&cr0, SampleFormat::U8))
        .expect("cr");

    for has_chroma in [false, true] {
        let guides = GuideRing::new(&client, &layout, has_chroma).expect("guide ring");
        let chroma_in = if has_chroma {
            ChromaInput::Planes {
                cb: &cb_buf,
                cr: &cr_buf,
                format: SampleFormat::U8,
                subsampling: sub,
            }
        } else {
            ChromaInput::None
        };

        build_guide_frame(
            &client,
            &f0_buf,
            0,
            None,
            &layout,
            &guides,
            chroma_in,
            &placeholder,
            CENSUS_TAU_MIN,
            CENSUS_TAU_SCALE,
        )
        .expect("g0");
        build_guide_frame(
            &client,
            &f1_buf,
            1,
            Some(0),
            &layout,
            &guides,
            chroma_in,
            &placeholder,
            CENSUS_TAU_MIN,
            CENSUS_TAU_SCALE,
        )
        .expect("g1");

        // Case 1: all-valid zero flow -> valid_count must equal exact l1_blocks (no OOB, no dir=1).
        repeat_scratch.reset(&client).expect("reset 1");
        run_repeat_check(
            &client,
            guides.slot(0),
            guides.slot(1),
            &layout,
            0,
            false,
            &ring,
            &repeat_scratch,
            has_chroma,
            &placeholder,
        )
        .expect("repeat 1");

        let zeros = vec![0.0_f32; flow_stride * 2];
        client.upload_into(&ring.flow_fwd, &zeros).expect("fwd 1");
        client.upload_into(&ring.flow_bwd, &zeros).expect("bwd 1");
        run_fb_consistency_and_cut(
            &client,
            guides.slot(0),
            guides.slot(1),
            &layout,
            &ring,
            0,
            &repeat_scratch,
            &params,
            has_chroma,
            &placeholder,
        )
        .expect("fb 1");

        let state1: Vec<u32> = client.read(&repeat_scratch.state).expect("state 1");
        let valid1 = state1[STATE_CUT_COUNTERS as usize];
        let edge_total1 = state1[(STATE_CUT_COUNTERS + 1) as usize];
        let edge_valid1 = state1[(STATE_CUT_COUNTERS + 2) as usize];
        assert_eq!(
            valid1, l1_blocks,
            "has_chroma={has_chroma}: all-valid zero flow must count exactly {l1_blocks} blocks, got {valid1}"
        );
        assert!(
            edge_total1 > 0 && edge_total1 <= l1_blocks,
            "has_chroma={has_chroma}: edge_total {edge_total1} out of range 1..={l1_blocks}"
        );
        assert_eq!(
            edge_valid1, edge_total1,
            "has_chroma={has_chroma}: all textured blocks must be valid ({edge_valid1} vs {edge_total1})"
        );

        // Case 2: all-OOB forward flow with zero backward flow -> valid counters must be 0.
        repeat_scratch.reset(&client).expect("reset 2");
        run_repeat_check(
            &client,
            guides.slot(0),
            guides.slot(1),
            &layout,
            0,
            false,
            &ring,
            &repeat_scratch,
            has_chroma,
            &placeholder,
        )
        .expect("repeat 2");

        let mut oob_fwd = vec![0.0_f32; flow_stride * 2];
        for b in 0..l1_blocks as usize {
            oob_fwd[b * 2] = -1000.0;
        }
        client.upload_into(&ring.flow_fwd, &oob_fwd).expect("fwd 2");
        client.upload_into(&ring.flow_bwd, &zeros).expect("bwd 2");
        run_fb_consistency_and_cut(
            &client,
            guides.slot(0),
            guides.slot(1),
            &layout,
            &ring,
            0,
            &repeat_scratch,
            &params,
            has_chroma,
            &placeholder,
        )
        .expect("fb 2");

        let state2: Vec<u32> = client.read(&repeat_scratch.state).expect("state 2");
        assert_eq!(
            state2[STATE_CUT_COUNTERS as usize], 0,
            "has_chroma={has_chroma}: all-OOB fwd must yield 0 valid blocks (dir=1 must not increment)"
        );
        assert_eq!(
            state2[(STATE_CUT_COUNTERS + 2) as usize],
            0,
            "has_chroma={has_chroma}: all-OOB fwd must yield 0 valid edge blocks"
        );
        assert!(
            state2[(STATE_CUT_COUNTERS + 1) as usize] <= l1_blocks,
            "has_chroma={has_chroma}: edge_total must not exceed l1_blocks"
        );

        // Case 3: fractional flow exercises 4x4 target patch preload across both textured and smooth regions.
        repeat_scratch.reset(&client).expect("reset 3");
        run_repeat_check(
            &client,
            guides.slot(0),
            guides.slot(1),
            &layout,
            0,
            false,
            &ring,
            &repeat_scratch,
            has_chroma,
            &placeholder,
        )
        .expect("repeat 3");

        let mut frac_fwd = vec![0.0_f32; flow_stride * 2];
        let mut frac_bwd = vec![0.0_f32; flow_stride * 2];
        for b in 0..l1_blocks as usize {
            frac_fwd[b * 2] = 2.5;
            frac_fwd[b * 2 + 1] = -1.5;
            frac_bwd[b * 2] = -2.5;
            frac_bwd[b * 2 + 1] = 1.5;
        }
        client.upload_into(&ring.flow_fwd, &frac_fwd).expect("fwd 3");
        client.upload_into(&ring.flow_bwd, &frac_bwd).expect("bwd 3");
        run_fb_consistency_and_cut(
            &client,
            guides.slot(0),
            guides.slot(1),
            &layout,
            &ring,
            0,
            &repeat_scratch,
            &params,
            has_chroma,
            &placeholder,
        )
        .expect("fb 3");

        let conf_fwd: Vec<f32> = client.read(&ring.conf_fwd).expect("conf_fwd 3");
        let conf_bwd: Vec<f32> = client.read(&ring.conf_bwd).expect("conf_bwd 3");
        let state3: Vec<u32> = client.read(&repeat_scratch.state).expect("state 3");
        assert!(
            conf_fwd[..l1_blocks as usize].iter().all(|c| c.is_finite()),
            "has_chroma={has_chroma}: conf_fwd must be finite"
        );
        assert!(
            conf_bwd[..l1_blocks as usize].iter().all(|c| c.is_finite()),
            "has_chroma={has_chroma}: conf_bwd must be finite"
        );
        assert!(
            state3[STATE_CUT_COUNTERS as usize] > 0 && state3[STATE_CUT_COUNTERS as usize] <= l1_blocks,
            "has_chroma={has_chroma}: fractional flow valid count out of range"
        );
        assert!(
            state3[(STATE_CUT_COUNTERS + 2) as usize] <= state3[(STATE_CUT_COUNTERS + 1) as usize],
            "has_chroma={has_chroma}: edge_valid must not exceed edge_total"
        );
    }
}
