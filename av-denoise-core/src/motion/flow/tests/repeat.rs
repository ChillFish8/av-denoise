use super::{gaussian_noise, pack_native_chroma};
use crate::SampleFormat;
use crate::engine::align::StorageAlign;
use crate::gpu::WORD_BYTES;
use crate::motion::chroma_map::Subsampling;
use crate::motion::flow::constants::{CENSUS_TAU_MIN, CENSUS_TAU_SCALE, PAIR_FLAG_REPEAT};
use crate::motion::flow::guide::{ChromaInput, GuideLayout, GuideRing, build_guide_frame};
use crate::motion::flow::repeat::{
    INDIRECT_SLOT_COUNT,
    IndirectSlot,
    PlannedFlowGroups,
    RepeatScratch,
    STATE_COUNT,
    STATE_HAS_NON_REPEAT,
    STATE_LAST_NON_REPEAT_SLOT,
    run_repeat_check,
    run_repeat_check_with_groups,
};
use crate::motion::flow::ring::{FlowRing, FlowRingLayout};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::harness::Still;
use crate::testing::test_gpu_client;

fn shift_frame(still: &Still, dx: i32, dy: i32) -> Vec<f32> {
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

#[test]
fn exact_and_near_exact_repeats_set_flag_zero_flows_and_zero_solver_indirect_args() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 4, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let guides = GuideRing::new(&client, &layout, false).expect("guide ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    scratch.reset(&client).expect("reset scratch");

    let still = Still::anime_cel(width, height);
    let f0 = client.upload(&still.luma).expect("upload f0");
    let f1_moved = client.upload(&shift_frame(&still, 16, 0)).expect("upload f1");
    let f2_exact = client.upload(&shift_frame(&still, 16, 0)).expect("upload f2");
    let jitter = gaussian_noise((width * height) as usize, 0.1 / 255.0, 42);
    let f3_data: Vec<f32> = shift_frame(&still, 16, 0)
        .into_iter()
        .zip(jitter)
        .map(|(v, n)| (v + n).clamp(0.0, 1.0))
        .collect();
    let f3_near = client.upload(&f3_data).expect("upload f3");

    // Pair 0->1: moving pair establishes D_ref.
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
    .expect("guide 0");
    build_guide_frame(
        &client,
        &f1_moved,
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
        &scratch,
        false,
        &placeholder,
    )
    .expect("repeat check 0->1");

    let flags: Vec<u32> = client.read(&ring.flags).expect("read flags");
    assert_eq!(flags[0] & PAIR_FLAG_REPEAT, 0, "moving pair must not be repeat");

    // Pair 1->2: exact repeat.
    build_guide_frame(
        &client,
        &f2_exact,
        0,
        Some(1),
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("guide 2");
    run_repeat_check(
        &client,
        guides.slot(1),
        guides.slot(0),
        &layout,
        1,
        true,
        &ring,
        &scratch,
        false,
        &placeholder,
    )
    .expect("repeat check 1->2");

    let flags: Vec<u32> = client.read(&ring.flags).expect("read flags 1->2");
    let stride = ring_layout.flags_stride_words() as usize;
    assert_eq!(flags[stride] & PAIR_FLAG_REPEAT, PAIR_FLAG_REPEAT);

    let indirect: Vec<u32> = client.read(&scratch.indirect).expect("read indirect");
    for slot in [
        IndirectSlot::L3,
        IndirectSlot::L2,
        IndirectSlot::L1,
        IndirectSlot::IcL1,
    ] {
        let base = slot as usize * 3;
        assert_eq!(
            &indirect[base..base + 3],
            &[0, 1, 1],
            "solver slot {slot:?} must be skipped"
        );
    }

    let flow_fwd: Vec<f32> = client.read(&ring.flow_fwd).expect("read flow_fwd");
    let conf_fwd: Vec<f32> = client.read(&ring.conf_fwd).expect("read conf_fwd");
    let flow_base = ring_layout.flow_stride_words() as usize;
    let conf_base = ring_layout.conf_stride_words() as usize;
    let l1_blocks = (layout.l1().width * layout.l1().height) as usize;
    assert!(
        flow_fwd[flow_base..flow_base + l1_blocks * 2]
            .iter()
            .all(|&v| v == 0.0)
    );
    assert!(
        conf_fwd[conf_base..conf_base + l1_blocks]
            .iter()
            .all(|&v| v == 1.0)
    );

    // Pair 2->3: near-exact 0.1/255 codec-jitter repeat.
    build_guide_frame(
        &client,
        &f3_near,
        1,
        Some(0),
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("guide 3");
    run_repeat_check(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        2,
        true,
        &ring,
        &scratch,
        false,
        &placeholder,
    )
    .expect("repeat check 2->3");
    let flags: Vec<u32> = client.read(&ring.flags).expect("read flags 2->3");
    assert_eq!(flags[2 * stride] & PAIR_FLAG_REPEAT, PAIR_FLAG_REPEAT);
}

#[test]
fn long_3s_4s_8s_hold_sequence_never_collapses_d_ref() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 12, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let guides = GuideRing::new(&client, &layout, false).expect("guide ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    scratch.reset(&client).expect("reset scratch");

    let still = Still::anime_cel(width, height);
    let pose0 = client.upload(&still.luma).expect("pose0");
    let pose1 = client.upload(&shift_frame(&still, 24, 0)).expect("pose1");
    let pose2 = client.upload(&shift_frame(&still, 48, 0)).expect("pose2");

    build_guide_frame(
        &client,
        &pose0,
        0,
        None,
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("guide pose0");
    // Pair 0: pose0 -> pose1 (active jump #1).
    build_guide_frame(
        &client,
        &pose1,
        1,
        Some(0),
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("guide pose1");
    run_repeat_check(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        0,
        false,
        &ring,
        &scratch,
        false,
        &placeholder,
    )
    .expect("pair 0");

    let mut prev_slot = 1usize;
    let mut curr_slot = 0usize;
    // 8 consecutive held repeats.
    for hold in 0..8u32 {
        build_guide_frame(
            &client,
            &pose1,
            curr_slot,
            Some(prev_slot),
            &layout,
            &guides,
            ChromaInput::None,
            &placeholder,
            CENSUS_TAU_MIN,
            CENSUS_TAU_SCALE,
        )
        .expect("guide hold");
        run_repeat_check(
            &client,
            guides.slot(prev_slot),
            guides.slot(curr_slot),
            &layout,
            1 + hold,
            false,
            &ring,
            &scratch,
            false,
            &placeholder,
        )
        .expect("repeat hold");
        std::mem::swap(&mut prev_slot, &mut curr_slot);
    }

    // Active jump #2 after 8 held frames.
    build_guide_frame(
        &client,
        &pose2,
        curr_slot,
        Some(prev_slot),
        &layout,
        &guides,
        ChromaInput::None,
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("guide pose2");
    run_repeat_check(
        &client,
        guides.slot(prev_slot),
        guides.slot(curr_slot),
        &layout,
        9,
        false,
        &ring,
        &scratch,
        false,
        &placeholder,
    )
    .expect("pair 9 jump");

    let flags: Vec<u32> = client.read(&ring.flags).expect("read flags");
    let stride = ring_layout.flags_stride_words() as usize;
    assert_eq!(flags[0] & PAIR_FLAG_REPEAT, 0);
    for hold in 0..8usize {
        assert_eq!(
            flags[(1 + hold) * stride] & PAIR_FLAG_REPEAT,
            PAIR_FLAG_REPEAT,
            "held frame {hold} must be flagged repeat"
        );
    }
    assert_eq!(flags[9 * stride] & PAIR_FLAG_REPEAT, 0);

    let state: Vec<u32> = client.read(&scratch.state).expect("read state");
    assert_eq!(
        state[STATE_COUNT as usize], 2,
        "only the 2 active jumps may enter D_ref"
    );
    assert_eq!(
        state[STATE_HAS_NON_REPEAT as usize], 0,
        "Stage 1 must not touch has_non_repeat"
    );
    assert_eq!(
        state[STATE_LAST_NON_REPEAT_SLOT as usize], 0,
        "Stage 1 must not touch last_non_repeat_slot"
    );
}

#[test]
fn noisy_static_tripod_frames_are_not_flagged_as_repeats() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 6, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let guides = GuideRing::new(&client, &layout, false).expect("guide ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    scratch.reset(&client).expect("reset scratch");

    let still = Still::synthetic(width, height);
    let make_noisy = |seed: u32| -> Vec<f32> {
        let noise = gaussian_noise((width * height) as usize, 6.0 / 255.0, seed);
        still
            .luma
            .iter()
            .zip(noise)
            .map(|(&s, n)| (s + n).clamp(0.0, 1.0))
            .collect()
    };

    let f0 = client.upload(&make_noisy(1)).expect("f0");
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
    .expect("guide 0");

    let mut prev_slot = 0usize;
    let mut curr_slot = 1usize;
    for pair in 0..5u32 {
        let frame = client.upload(&make_noisy(10 + pair)).expect("noisy frame");
        build_guide_frame(
            &client,
            &frame,
            curr_slot,
            Some(prev_slot),
            &layout,
            &guides,
            ChromaInput::None,
            &placeholder,
            CENSUS_TAU_MIN,
            CENSUS_TAU_SCALE,
        )
        .expect("guide noisy");
        run_repeat_check(
            &client,
            guides.slot(prev_slot),
            guides.slot(curr_slot),
            &layout,
            pair,
            false,
            &ring,
            &scratch,
            false,
            &placeholder,
        )
        .expect("repeat check noisy");
        std::mem::swap(&mut prev_slot, &mut curr_slot);
    }

    let flags: Vec<u32> = client.read(&ring.flags).expect("read flags");
    let stride = ring_layout.flags_stride_words() as usize;
    for pair in 0..5usize {
        assert_eq!(
            flags[pair * stride] & PAIR_FLAG_REPEAT,
            0,
            "independent noisy tripod pair {pair} must not be flagged repeat"
        );
    }
}

#[test]
fn sparse_isoluminant_chroma_line_wakes_patchmatch_while_jitter_stays_repeat() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 4, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let guides = GuideRing::new(&client, &layout, true).expect("chroma guide ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    scratch.reset(&client).expect("reset scratch");

    let sub = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };
    let cw = width / 2;
    let ch = height / 2;
    let flat_luma = client
        .upload(&vec![0.5_f32; (width * height) as usize])
        .expect("flat luma");

    let make_line_chroma = |line_x_luma: u32| -> (Vec<f32>, Vec<f32>) {
        let mut cb = vec![0.5_f32; (cw * ch) as usize];
        let mut cr = vec![0.5_f32; (cw * ch) as usize];
        let cx0 = line_x_luma / 2;
        for cy in 0..ch {
            for cx in cx0..(cx0 + 2).min(cw) {
                let idx = (cy * cw + cx) as usize;
                cb[idx] = 0.5 + 64.0 / 255.0;
                cr[idx] = 0.5 - 64.0 / 255.0;
            }
        }

        (cb, cr)
    };

    // Frame 0: line at x=40; Frame 1: line shifted by 12 px to x=52 (< 10% of 16x16 blocks).
    let (cb0, cr0) = make_line_chroma(40);
    let (cb1, cr1) = make_line_chroma(52);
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
    .expect("guide 0");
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
    .expect("guide 1");
    run_repeat_check(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        0,
        false,
        &ring,
        &scratch,
        true,
        &placeholder,
    )
    .expect("repeat sparse line");

    let flags: Vec<u32> = client.read(&ring.flags).expect("read flags");
    assert_eq!(
        flags[0] & PAIR_FLAG_REPEAT,
        0,
        "sparse isoluminant chroma line must not be flagged PAIR_FLAG_REPEAT"
    );
    let indirect: Vec<u32> = client.read(&scratch.indirect).expect("read indirect");
    let l1_base = IndirectSlot::L1 as usize * 3;
    assert!(
        indirect[l1_base] > 0,
        "sparse isoluminant chroma line must schedule non-zero PatchMatch groups"
    );

    // Pair 1->2: 0.1/255 codec jitter in luma + F32 chroma must stay flagged PAIR_FLAG_REPEAT.
    let luma_jit: Vec<f32> = gaussian_noise((width * height) as usize, 0.1 / 255.0, 91)
        .into_iter()
        .map(|n| (0.5 + n).clamp(0.0, 1.0))
        .collect();
    let cb_jit: Vec<f32> = cb1
        .iter()
        .zip(gaussian_noise((cw * ch) as usize, 0.1 / 255.0, 92))
        .map(|(&v, n)| (v + n).clamp(0.0, 1.0))
        .collect();
    let cr_jit: Vec<f32> = cr1
        .iter()
        .zip(gaussian_noise((cw * ch) as usize, 0.1 / 255.0, 93))
        .map(|(&v, n)| (v + n).clamp(0.0, 1.0))
        .collect();
    let luma_jit_buf = client.upload(&luma_jit).expect("luma jit");
    let cb_jit_buf = client
        .upload(&pack_native_chroma(&cb_jit, SampleFormat::F32))
        .expect("cb jit");
    let cr_jit_buf = client
        .upload(&pack_native_chroma(&cr_jit, SampleFormat::F32))
        .expect("cr jit");
    let cb1_f32_buf = client
        .upload(&pack_native_chroma(&cb1, SampleFormat::F32))
        .expect("cb1 f32");
    let cr1_f32_buf = client
        .upload(&pack_native_chroma(&cr1, SampleFormat::F32))
        .expect("cr1 f32");

    build_guide_frame(
        &client,
        &flat_luma,
        0,
        None,
        &layout,
        &guides,
        ChromaInput::Planes {
            cb: &cb1_f32_buf,
            cr: &cr1_f32_buf,
            format: SampleFormat::F32,
            subsampling: sub,
        },
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("guide base f32");
    build_guide_frame(
        &client,
        &luma_jit_buf,
        1,
        Some(0),
        &layout,
        &guides,
        ChromaInput::Planes {
            cb: &cb_jit_buf,
            cr: &cr_jit_buf,
            format: SampleFormat::F32,
            subsampling: sub,
        },
        &placeholder,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("guide jit f32");
    run_repeat_check(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        1,
        false,
        &ring,
        &scratch,
        true,
        &placeholder,
    )
    .expect("repeat jitter");

    let flags2: Vec<u32> = client.read(&ring.flags).expect("read flags2");
    let stride = ring_layout.flags_stride_words() as usize;
    assert_eq!(
        flags2[stride] & PAIR_FLAG_REPEAT,
        PAIR_FLAG_REPEAT,
        "0.1/255 codec jitter in luma + chroma must remain flagged PAIR_FLAG_REPEAT"
    );
}

#[test]
fn repeat_decide_populates_all_nine_indirect_slots_for_moving_and_repeat_pairs() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let layout = GuideLayout::new(width, height);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 4, align);
    let ring = FlowRing::new(&client, ring_layout).expect("flow ring");
    let guides = GuideRing::new(&client, &layout, false).expect("guide ring");
    let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
    let scratch = RepeatScratch::new(&client, &layout).expect("repeat scratch");
    scratch.reset(&client).expect("reset scratch");

    let still = Still::anime_cel(width, height);
    let f0 = client.upload(&still.luma).expect("upload f0");
    let f1_moved = client.upload(&shift_frame(&still, 16, 0)).expect("upload f1");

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
    .expect("guide 0");
    build_guide_frame(
        &client,
        &f1_moved,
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

    let planned = PlannedFlowGroups {
        ic: [11, 7],
        l0_refine: [5, 9],
        pm_l1: [3, 6],
        pm_refine: [4, 8],
    };

    run_repeat_check_with_groups(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        0,
        true,
        planned,
        &ring,
        &scratch,
        false,
        &placeholder,
    )
    .expect("moving pair with subpixel");

    let indirect_sub: Vec<u32> = client.read(&scratch.indirect).expect("read indirect subpixel");
    assert_eq!(indirect_sub.len(), (INDIRECT_SLOT_COUNT * 3) as usize);
    assert_eq!(
        &indirect_sub[IndirectSlot::IcL1 as usize * 3..][..3],
        &[11, 7, 2],
        "moving pair with subpixel must populate IcL1 from planned.ic"
    );
    assert_eq!(
        &indirect_sub[IndirectSlot::CutDecide as usize * 3..][..3],
        &[1, 1, 1],
        "moving pair must schedule CutDecide"
    );
    assert_eq!(
        &indirect_sub[IndirectSlot::L0Refine as usize * 3..][..3],
        &[5, 9, 2],
        "moving pair must populate L0Refine from planned.l0_refine"
    );
    assert_eq!(
        &indirect_sub[IndirectSlot::PmL1Step as usize * 3..][..3],
        &[3, 6, 2],
        "moving pair must populate PmL1Step from planned.pm_l1"
    );
    assert_eq!(
        &indirect_sub[IndirectSlot::PmRefine as usize * 3..][..3],
        &[4, 8, 2],
        "moving pair must populate PmRefine from planned.pm_refine"
    );

    run_repeat_check_with_groups(
        &client,
        guides.slot(0),
        guides.slot(1),
        &layout,
        1,
        false,
        planned,
        &ring,
        &scratch,
        false,
        &placeholder,
    )
    .expect("moving pair without subpixel");

    let indirect_no_sub: Vec<u32> = client.read(&scratch.indirect).expect("read indirect no subpixel");
    assert_eq!(
        &indirect_no_sub[IndirectSlot::IcL1 as usize * 3..][..3],
        &[0, 1, 1],
        "moving pair without subpixel must zero IcL1"
    );
    assert_eq!(
        &indirect_no_sub[IndirectSlot::L0Refine as usize * 3..][..3],
        &[5, 9, 2],
        "moving pair without subpixel must still populate L0Refine"
    );
    assert_eq!(
        &indirect_no_sub[IndirectSlot::PmL1Step as usize * 3..][..3],
        &[3, 6, 2],
        "moving pair without subpixel must still populate PmL1Step"
    );
    assert_eq!(
        &indirect_no_sub[IndirectSlot::PmRefine as usize * 3..][..3],
        &[4, 8, 2],
        "moving pair without subpixel must still populate PmRefine"
    );

    // Held repeat pair: identical guide slots.
    run_repeat_check_with_groups(
        &client,
        guides.slot(1),
        guides.slot(1),
        &layout,
        2,
        true,
        planned,
        &ring,
        &scratch,
        false,
        &placeholder,
    )
    .expect("repeat pair");

    let indirect_rep: Vec<u32> = client.read(&scratch.indirect).expect("read indirect repeat");
    assert!(
        indirect_rep[IndirectSlot::ZeroEmit as usize * 3] > 0,
        "repeat pair must schedule ZeroEmit"
    );
    for slot in [
        IndirectSlot::L4,
        IndirectSlot::L3,
        IndirectSlot::L2,
        IndirectSlot::L1,
        IndirectSlot::IcL1,
        IndirectSlot::CutDecide,
        IndirectSlot::L0Refine,
        IndirectSlot::PmL1Step,
        IndirectSlot::PmRefine,
    ] {
        let base = slot as usize * 3;
        assert_eq!(
            &indirect_rep[base..base + 3],
            &[0, 1, 1],
            "repeat pair must zero indirect slot {slot:?}"
        );
    }
}
