use super::gaussian_noise;
use crate::engine::align::StorageAlign;
use crate::motion::flow::constants::{CENSUS_TAU_MIN, CENSUS_TAU_SCALE, PAIR_FLAG_REPEAT};
use crate::motion::flow::guide::{GuideLayout, GuideRing, build_guide_frame};
use crate::motion::flow::repeat::{
    IndirectSlot,
    RepeatScratch,
    STATE_COUNT,
    STATE_HAS_NON_REPEAT,
    STATE_LAST_NON_REPEAT_SLOT,
    run_repeat_check,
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
    let mut guides = GuideRing::new(&client, &layout).expect("guide ring");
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
        &layout,
        &mut guides,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("guide 0");
    build_guide_frame(
        &client,
        &f1_moved,
        1,
        &layout,
        &mut guides,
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
    )
    .expect("repeat check 0->1");

    let flags: Vec<u32> = client.read(&ring.flags).expect("read flags");
    assert_eq!(flags[0] & PAIR_FLAG_REPEAT, 0, "moving pair must not be repeat");

    // Pair 1->2: exact repeat.
    build_guide_frame(
        &client,
        &f2_exact,
        0,
        &layout,
        &mut guides,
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
        &layout,
        &mut guides,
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
    let mut guides = GuideRing::new(&client, &layout).expect("guide ring");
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
        &layout,
        &mut guides,
        CENSUS_TAU_MIN,
        CENSUS_TAU_SCALE,
    )
    .expect("guide pose0");
    // Pair 0: pose0 -> pose1 (active jump #1).
    build_guide_frame(
        &client,
        &pose1,
        1,
        &layout,
        &mut guides,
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
            &layout,
            &mut guides,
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
        )
        .expect("repeat hold");
        std::mem::swap(&mut prev_slot, &mut curr_slot);
    }

    // Active jump #2 after 8 held frames.
    build_guide_frame(
        &client,
        &pose2,
        curr_slot,
        &layout,
        &mut guides,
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
    let mut guides = GuideRing::new(&client, &layout).expect("guide ring");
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
        &layout,
        &mut guides,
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
            &layout,
            &mut guides,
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
