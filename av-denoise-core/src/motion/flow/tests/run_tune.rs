use crate::motion::flow::params::FlowParams;
use crate::motion::flow::run::FlowPass;
use crate::testing::test_gpu_client;
use crate::tune::sites::{
    FLOW_GUIDE_PREFILTER,
    FLOW_IC_SUBPIXEL,
    FLOW_L0_REFINE,
    FLOW_PM_L1,
    FlowGuidePrefilterCandidate,
    FlowIcSubpixelCandidate,
    FlowL0RefineCandidate,
    FlowPmL1Candidate,
    flow_guide_prefilter_key,
    flow_ic_subpixel_key,
    flow_l0_refine_key,
    flow_pm_l1_key,
};
use crate::tune::{
    DeviceLimits,
    EngineKernels,
    KernelSelector,
    Legality,
    SiteCandidate,
    TuneLedger,
    TunePhase,
};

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

fn shift_right_clamped(plane: &[f32], width: u32, shift: usize) -> Vec<f32> {
    let mut shifted = Vec::with_capacity(plane.len());
    for row in plane.chunks(width as usize) {
        for col in 0..width as usize {
            shifted.push(row[col.saturating_sub(shift)]);
        }
    }

    shifted
}

fn run_pair_flow_fwd(
    client: &crate::gpu::GpuClient,
    selector: &KernelSelector,
    width: u32,
    height: u32,
    f0: &crate::gpu::GpuBuffer,
    f1: &crate::gpu::GpuBuffer,
) -> Vec<f32> {
    let mut pass = FlowPass::new(client, width, height, 2, 6, FlowParams::default()).expect("new");
    pass.add_frame_with_selector(client, selector, 0, f0)
        .expect("add f0");
    pass.add_frame_with_selector(client, selector, 1, f1)
        .expect("add f1");
    let fwd: Vec<f32> = client.read(pass.pair_ring().flow_fwd).expect("read fwd");
    let slot = pass.pair_slot(1).expect("pair slot 1") as usize;
    let stride = pass.pair_ring().layout.flow_stride_words() as usize;

    fwd[slot * stride..(slot + 1) * stride].to_vec()
}

fn assert_flow_close(base: &[f32], cand: &[f32], max_allowed_epe: f32, label: &str) {
    let mut max_epe = 0.0_f32;
    for (base_vec, cand_vec) in base.as_chunks::<2>().0.iter().zip(cand.as_chunks::<2>().0.iter()) {
        let epe = (base_vec[0] - cand_vec[0]).hypot(base_vec[1] - cand_vec[1]);
        assert!(epe.is_finite(), "{label} produced non-finite flow");
        max_epe = max_epe.max(epe);
    }

    assert!(
        max_epe <= max_allowed_epe,
        "{label} max composed flow EPE {max_epe:.4} exceeded {max_allowed_epe} px"
    );
}

#[test]
fn textured_bench_frame_activates_nearly_all_ic_subpixel_blocks() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let still = make_textured_bench_frame(width, height);
    let moved = shift_right_clamped(&still, width, 6);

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
    let moved = shift_right_clamped(&still, width, 6);

    let still_buf = client.upload(&still).expect("upload still");
    let moved_buf = client.upload(&moved).expect("upload moved");
    let baseline = KernelSelector::baseline(&client);
    let base_slice = run_pair_flow_fwd(&client, &baseline, width, height, &still_buf, &moved_buf);

    let limits = DeviceLimits::from_gpu_client(&client);
    let legality = Legality::default();

    for &candidate in FlowIcSubpixelCandidate::ALL {
        if !candidate.fits_device(&limits, &legality) {
            continue;
        }

        let selector = KernelSelector::baseline(&client).with_override(FLOW_IC_SUBPIXEL, candidate.name());
        let cand_slice = run_pair_flow_fwd(&client, &selector, width, height, &still_buf, &moved_buf);
        assert_flow_close(&base_slice, &cand_slice, 0.1, candidate.name());
    }
}

#[test]
fn flow_pass_skips_ic_census_on_held_repeat_and_handles_mid_frame_switch() {
    let client = test_gpu_client();
    let (width, height) = (128_u32, 96_u32);
    let params = FlowParams::default();
    let still = make_textured_bench_frame(width, height);
    let f0 = client.upload(&still).expect("upload f0");
    let f1 = client
        .upload(&shift_right_clamped(&still, width, 4))
        .expect("upload f1");
    let f2 = client
        .upload(&shift_right_clamped(&still, width, 8))
        .expect("upload f2");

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

#[test]
fn flow_pass_tunes_and_overrides_flow_l0_refine_via_indirect_dispatch() {
    let client = test_gpu_client();
    let (width, height) = (128_u32, 96_u32);
    let params = FlowParams::default();
    let still = make_textured_bench_frame(width, height);
    let f0 = client.upload(&still).expect("upload f0");
    let f1 = client
        .upload(&shift_right_clamped(&still, width, 6))
        .expect("upload f1");
    let f2 = client
        .upload(&shift_right_clamped(&still, width, 12))
        .expect("upload f2");

    let baseline = KernelSelector::baseline(&client);
    let base_slice = run_pair_flow_fwd(&client, &baseline, width, height, &f0, &f1);

    let limits = DeviceLimits::from_gpu_client(&client);
    let legality = Legality::default();

    for &candidate in FlowL0RefineCandidate::ALL {
        if !candidate.fits_device(&limits, &legality) {
            continue;
        }

        let selector = KernelSelector::baseline(&client).with_override(FLOW_L0_REFINE, candidate.name());
        let cand_slice = run_pair_flow_fwd(&client, &selector, width, height, &f0, &f1);
        assert_flow_close(&base_slice, &cand_slice, 0.25, candidate.name());
    }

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

    let l0_key = flow_l0_refine_key(width, height);
    let census = ledger.take_census();
    let entry = census
        .get(&l0_key)
        .expect("FLOW_L0_REFINE must be observed during moving census frame");
    assert_eq!(
        entry.launches, 1,
        "held repeat pair 1->2 must skip L0 refine census launch (got {} launches)",
        entry.launches
    );

    ledger.set_phase(TunePhase::Tune);
    ledger.set_target(l0_key.clone());
    pass.add_frame_with_selector(&client, &selector, 3, &f2)
        .expect("f3 tune moving pair");

    assert!(
        ledger.target_settled(),
        "FLOW_L0_REFINE target must settle during moving tune frame"
    );
    assert!(
        !ledger.failed().contains(&l0_key),
        "FLOW_L0_REFINE tuning must succeed without failure"
    );
}

#[test]
fn flow_pass_tunes_and_overrides_flow_guide_prefilter() {
    let client = test_gpu_client();
    let (width, height) = (128_u32, 96_u32);
    let params = FlowParams::default();
    let still = make_textured_bench_frame(width, height);
    let f0 = client.upload(&still).expect("upload f0");
    let f1 = client
        .upload(&shift_right_clamped(&still, width, 6))
        .expect("upload f1");

    let baseline = KernelSelector::baseline(&client);
    let base_slice = run_pair_flow_fwd(&client, &baseline, width, height, &f0, &f1);
    let limits = DeviceLimits::from_gpu_client(&client);

    for &candidate in FlowGuidePrefilterCandidate::ALL {
        if limits.plane_size_min < candidate.min_plane_size() {
            continue;
        }

        let selector =
            KernelSelector::baseline(&client).with_override(FLOW_GUIDE_PREFILTER, candidate.name());
        let cand_slice = run_pair_flow_fwd(&client, &selector, width, height, &f0, &f1);
        assert_flow_close(&base_slice, &cand_slice, 0.05, candidate.name());
    }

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

    let prefilter_key = flow_guide_prefilter_key(width, height);
    let census = ledger.take_census();
    let entry = census
        .get(&prefilter_key)
        .expect("FLOW_GUIDE_PREFILTER must be observed during census");
    assert_eq!(
        entry.launches, 3,
        "Stage 0 prefilter must run on every frame including repeats (got {} launches)",
        entry.launches
    );

    ledger.set_phase(TunePhase::Tune);
    ledger.set_target(prefilter_key.clone());
    pass.add_frame_with_selector(&client, &selector, 3, &f1)
        .expect("f3 tune prefilter");

    assert!(
        ledger.target_settled(),
        "FLOW_GUIDE_PREFILTER target must settle during tune frame"
    );
    assert!(
        !ledger.failed().contains(&prefilter_key),
        "FLOW_GUIDE_PREFILTER tuning must succeed without failure"
    );
}

#[test]
fn flow_pass_tunes_and_overrides_flow_pm_l1_via_indirect_dispatch() {
    let client = test_gpu_client();
    let (width, height) = (128_u32, 96_u32);
    let params = FlowParams::default();
    let still = make_textured_bench_frame(width, height);
    let f0 = client.upload(&still).expect("upload f0");
    let f1 = client
        .upload(&shift_right_clamped(&still, width, 6))
        .expect("upload f1");
    let f2 = client
        .upload(&shift_right_clamped(&still, width, 12))
        .expect("upload f2");

    let baseline = KernelSelector::baseline(&client);
    let base_slice = run_pair_flow_fwd(&client, &baseline, width, height, &f0, &f1);

    let limits = DeviceLimits::from_gpu_client(&client);
    let legality = Legality::default();

    for &candidate in FlowPmL1Candidate::ALL {
        if !candidate.fits_device(&limits, &legality) {
            continue;
        }

        let selector = KernelSelector::baseline(&client).with_override(FLOW_PM_L1, candidate.name());
        let cand_slice = run_pair_flow_fwd(&client, &selector, width, height, &f0, &f1);
        assert_flow_close(&base_slice, &cand_slice, 0.0, candidate.name());
    }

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

    let l1 = pass.guide_layout().l1();
    let pm_l1_key = flow_pm_l1_key(l1.width, l1.height, false);
    let census = ledger.take_census();
    let entry = census
        .get(&pm_l1_key)
        .expect("FLOW_PM_L1 must be observed during moving census frame");
    assert_eq!(
        entry.launches, 4,
        "one moving pair runs 4 L1 propagate strides and held repeat pair 1->2 skips census (got {} launches)",
        entry.launches
    );

    ledger.set_phase(TunePhase::Tune);
    ledger.set_target(pm_l1_key.clone());
    pass.add_frame_with_selector(&client, &selector, 3, &f2)
        .expect("f3 tune moving pair");

    assert!(
        ledger.target_settled(),
        "FLOW_PM_L1 target must settle during moving tune frame"
    );
    assert!(
        !ledger.failed().contains(&pm_l1_key),
        "FLOW_PM_L1 tuning must succeed without failure"
    );
}
