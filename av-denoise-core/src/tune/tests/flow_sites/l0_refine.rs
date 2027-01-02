use super::{bilinear_shift, flat_grain_frame, limits_with, textured_frame};
use crate::gpu::WORD_BYTES;
use crate::motion::flow::guide::{
    ChromaInput,
    GuideLayout,
    GuideRing,
    build_guide_frame,
    pack_l0_unorm16x2_host,
};
use crate::motion::flow::params::FlowParams;
use crate::motion::flow::patchmatch::{FlowSoaBuffers, PatchMatchScratch};
use crate::testing::test_gpu_client;
use crate::tune::sites::{
    FLOW_L0_REFINE,
    FlowL0RefineCandidate,
    FlowL0RefineSite,
    compare_l0_refine_outputs,
};
use crate::tune::{
    CompareResult,
    DeviceLimits,
    FidelityClass,
    Legality,
    SiteCandidate,
    VariantSite,
    fit_candidates,
};

struct L0RefineFixture {
    layout: GuideLayout,
    guides: GuideRing,
    pm_scratch: PatchMatchScratch,
}

impl L0RefineFixture {
    fn new(
        client: &crate::gpu::GpuClient,
        width: u32,
        height: u32,
        frame0: &[f32],
        frame1: &[f32],
        init_fwd: impl Fn(u32, u32) -> [f32; 3],
        init_bwd: impl Fn(u32, u32) -> [f32; 3],
    ) -> Self {
        let layout = GuideLayout::new(width, height);
        let guides = GuideRing::new(client, &layout, false).expect("guide ring");
        let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
        let pm_scratch = PatchMatchScratch::new(client, &layout).expect("pm scratch");
        let params = FlowParams::default();

        let buf0 = client.upload(frame0).expect("upload f0");
        let buf1 = client.upload(frame1).expect("upload f1");
        build_guide_frame(
            client,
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
            client,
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

        let l1 = layout.l1();
        let dir_stride = pm_scratch.dir_stride_words() as usize;
        let cost_stride = pm_scratch.cost_dir_stride_words() as usize;
        let mut init_xy = vec![0.0_f32; dir_stride * 2];
        let mut init_cost = vec![0.0_f32; cost_stride * 2];

        for by in 0..l1.height {
            for bx in 0..l1.width {
                let block = (by * l1.width + bx) as usize;
                let fwd = init_fwd(bx, by);
                let bwd = init_bwd(bx, by);
                init_xy[block * 2] = fwd[0];
                init_xy[block * 2 + 1] = fwd[1];
                init_cost[block] = fwd[2];
                init_xy[dir_stride + block * 2] = bwd[0];
                init_xy[dir_stride + block * 2 + 1] = bwd[1];
                init_cost[cost_stride + block] = bwd[2];
            }
        }

        client
            .upload_into(&pm_scratch.ping.xy, &init_xy)
            .expect("upload init xy");
        client
            .upload_into(&pm_scratch.ping.cost, &init_cost)
            .expect("upload init cost");

        Self {
            layout,
            guides,
            pm_scratch,
        }
    }

    fn site<'a>(&'a self, client: &'a crate::gpu::GpuClient) -> FlowL0RefineSite<'a> {
        FlowL0RefineSite {
            client,
            prev_guide: self.guides.slot(0),
            curr_guide: self.guides.slot(1),
            layout: &self.layout,
            in_xy: &self.pm_scratch.ping.xy,
            out_flows: &self.pm_scratch.pong,
            dir_stride_words: self.pm_scratch.dir_stride_words(),
        }
    }
}

fn assert_all_legal_l0_candidates_pass(
    client: &crate::gpu::GpuClient,
    site: &FlowL0RefineSite<'_>,
    label: &str,
) {
    let limits = DeviceLimits::from_gpu_client(client);
    let candidates = fit_candidates(site, &limits).expect("fit l0 candidates");
    let baseline = site.baseline();
    let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
    site.launch(baseline, &baseline_outputs).expect("launch baseline");

    let candidate_outputs = site.scratch_outputs().expect("candidate scratch");

    for candidate in candidates {
        site.clear_outputs(&candidate_outputs)
            .expect("clear candidate scratch");
        site.launch(candidate, &candidate_outputs)
            .expect("launch candidate");

        let verdict = site
            .verify_candidate(candidate, &baseline_outputs, &candidate_outputs)
            .expect("verify candidate");
        assert_eq!(
            verdict,
            CompareResult::Pass,
            "{label}: candidate {} failed verify_candidate: {verdict:?}",
            candidate.name()
        );
    }
}

#[test]
fn flow_l0_refine_legality_and_deterministic_filter() {
    let client = test_gpu_client();
    let frame = textured_frame(64, 64);
    let fixture = L0RefineFixture::new(
        &client,
        64,
        64,
        &frame,
        &frame,
        |_, _| [0.0, 0.0, 0.25],
        |_, _| [0.0, 0.0, 0.25],
    );
    let site = fixture.site(&client);
    let legality = Legality::default();

    let xe2_16k = limits_with(16, 32, 16 * 1024);
    let fitted_xe2 = fit_candidates(&site, &xe2_16k).expect("xe2 16k");
    assert_eq!(
        fitted_xe2,
        vec![
            FlowL0RefineCandidate::Wg16x16,
            FlowL0RefineCandidate::Wg8x8Tiled,
            FlowL0RefineCandidate::Sub32B4,
            FlowL0RefineCandidate::Sub32B8,
            FlowL0RefineCandidate::Sub16B8,
        ],
        "Xe2 with 16 KiB SLM must allow all 5 L0 refine candidates"
    );
    for &candidate in FlowL0RefineCandidate::ALL {
        let should_fit = candidate != FlowL0RefineCandidate::Sub64B4;
        assert_eq!(
            candidate.fits_device(&xe2_16k, &legality),
            should_fit,
            "candidate {} fit mismatch on 16 KiB Xe2 limits",
            candidate.name()
        );
    }

    let wave32 = limits_with(32, 32, 16 * 1024);
    let fitted_wave32 = fit_candidates(&site, &wave32).expect("wave32");
    assert_eq!(
        fitted_wave32,
        vec![
            FlowL0RefineCandidate::Wg16x16,
            FlowL0RefineCandidate::Wg8x8Tiled,
            FlowL0RefineCandidate::Sub32B4,
            FlowL0RefineCandidate::Sub32B8,
        ],
        "fixed wave32 must drop Sub16B8 and Sub64B4"
    );

    let wave64 = limits_with(64, 64, 64 * 1024);
    let fitted_wave64 = fit_candidates(&site, &wave64).expect("wave64");
    assert_eq!(
        fitted_wave64,
        vec![
            FlowL0RefineCandidate::Wg16x16,
            FlowL0RefineCandidate::Wg8x8Tiled,
            FlowL0RefineCandidate::Sub64B4,
        ],
        "wave64 Vega must allow both exact variants plus Sub64B4"
    );

    let exact_only: Vec<_> = FlowL0RefineCandidate::ALL
        .iter()
        .copied()
        .filter(|candidate| candidate.fidelity().class() == FidelityClass::Exact)
        .collect();
    assert_eq!(
        exact_only,
        vec![FlowL0RefineCandidate::Wg16x16, FlowL0RefineCandidate::Wg8x8Tiled,],
        "deterministic mode must permit Wg16x16 and Wg8x8Tiled"
    );
    assert_eq!(FlowL0RefineCandidate::SITE, FLOW_L0_REFINE);
}

#[test]
fn flow_l0_refine_verify_candidate_passes_exact_and_tie_aware_rounding() {
    let client = test_gpu_client();

    for (width, height, label) in [
        (33_u32, 17_u32, "odd_33x17"),
        (70_u32, 45_u32, "odd_70x45"),
        (333_u32, 217_u32, "odd_333x217"),
    ] {
        let mut base = textured_frame(width, height);
        if width == 333 {
            // Mix flat (src_mad < 0.001) strips with textured strips across trailing OOB subgroups.
            for row in 0..height {
                for col in 0..width {
                    if (col / 32) % 2 == 1 {
                        base[(row * width + col) as usize] = 0.5;
                    }
                }
            }
        }
        let shifted = bilinear_shift(&base, width, height, 6.0, -3.0);
        let fixture = L0RefineFixture::new(
            &client,
            width,
            height,
            &base,
            &shifted,
            |_, _| [4.0, -4.0, 0.25],
            |_, _| [-4.0, 4.0, 0.25],
        );
        assert_all_legal_l0_candidates_pass(&client, &fixture.site(&client), label);
    }

    let textured0 = textured_frame(128, 96);
    let textured1 = bilinear_shift(&textured0, 128, 96, 6.0, -3.0);
    let textured_fix = L0RefineFixture::new(
        &client,
        128,
        96,
        &textured0,
        &textured1,
        |_, _| [4.0, -4.0, 0.3],
        |_, _| [-4.0, 4.0, 0.4],
    );
    assert_all_legal_l0_candidates_pass(&client, &textured_fix.site(&client), "textured_pan_128x96");

    let grain0 = flat_grain_frame(128, 96, 100);
    let grain1 = flat_grain_frame(128, 96, 200);
    let grain_fix = L0RefineFixture::new(
        &client,
        128,
        96,
        &grain0,
        &grain1,
        |_, _| [0.0, 0.0, 0.5],
        |_, _| [0.0, 0.0, 0.5],
    );
    assert_all_legal_l0_candidates_pass(&client, &grain_fix.site(&client), "noisy_grain_128x96");

    // Flat luma with non-zero coarse L1 anchor exercises chroma-locked flat L0 preservation.
    let flat = vec![0.5_f32; (128 * 96) as usize];
    let flat_fix = L0RefineFixture::new(
        &client,
        128,
        96,
        &flat,
        &flat,
        |_, _| [8.0, -4.0, 0.125],
        |_, _| [-8.0, 4.0, 0.25],
    );
    assert_all_legal_l0_candidates_pass(&client, &flat_fix.site(&client), "flat_chroma_locked_128x96");
}

#[test]
fn flow_l0_refine_verify_candidate_rejects_corrupted_outputs() {
    let client = test_gpu_client();
    let (width, height) = (128_u32, 96_u32);
    let frame0 = textured_frame(width, height);
    let frame1 = bilinear_shift(&frame0, width, height, 6.0, -3.0);
    let fixture = L0RefineFixture::new(
        &client,
        width,
        height,
        &frame0,
        &frame1,
        |_, _| [4.0, -4.0, 0.25],
        |_, _| [-4.0, 4.0, 0.25],
    );
    let site = fixture.site(&client);
    let base_out = site.scratch_outputs().expect("baseline scratch");
    site.launch(site.baseline(), &base_out).expect("launch baseline");

    let base_xy: Vec<f32> = client.read(&base_out.xy).expect("read base xy");
    let base_cost: Vec<f32> = client.read(&base_out.cost).expect("read base cost");
    let make_perturbed = |xy: &[f32], cost: &[f32]| -> FlowSoaBuffers {
        let out = site.scratch_outputs().expect("perturbed scratch");
        client.upload_into(&out.xy, xy).expect("upload perturbed xy");
        client
            .upload_into(&out.cost, cost)
            .expect("upload perturbed cost");
        out
    };

    // Matched block with sad error > 1e-5 must fail.
    let mut matched_cost = base_cost.clone();
    matched_cost[0] += 5.0e-5;
    let matched_out = make_perturbed(&base_xy, &matched_cost);
    let matched_verdict = site
        .verify_candidate(FlowL0RefineCandidate::Sub32B4, &base_out, &matched_out)
        .expect("verify matched sad");
    assert!(
        matches!(matched_verdict, CompareResult::Fail(_)),
        "matched block sad delta 5e-5 must fail verify_candidate"
    );

    // Tie-broken block with sad error > 2e-4 must fail.
    let mut tie_xy = base_xy.clone();
    let mut tie_cost = base_cost.clone();
    tie_xy[0] += 1.0;
    tie_cost[0] += 5.0e-4;
    let tie_out = make_perturbed(&tie_xy, &tie_cost);
    let tie_verdict = site
        .verify_candidate(FlowL0RefineCandidate::Sub32B4, &base_out, &tie_out)
        .expect("verify tie sad");
    assert!(
        matches!(tie_verdict, CompareResult::Fail(_)),
        "tie-broken block sad delta 5e-4 must fail verify_candidate"
    );

    // More than 0.5% of blocks changing vectors (even with identical sad) must fail.
    let l1 = fixture.layout.l1();
    let total_blocks = (l1.width * l1.height * 2) as usize;
    let excessive_ties = total_blocks / 200 + 2;
    let mut many_ties = base_xy.clone();
    for block in 0..excessive_ties {
        many_ties[block * 2] += 1.0;
    }
    let many_ties_out = make_perturbed(&many_ties, &base_cost);
    let many_ties_verdict = site
        .verify_candidate(FlowL0RefineCandidate::Sub32B4, &base_out, &many_ties_out)
        .expect("verify many ties");
    assert!(
        matches!(many_ties_verdict, CompareResult::Fail(_)),
        "tie-break rate above 0.5% must fail verify_candidate"
    );
}

#[test]
fn flow_l0_refine_verify_candidate_tolerates_src_mad_threshold_boundary() {
    // Direct verifier checks on matched vectors when one side takes the flat early-out (sad == 0.0).
    let base_xy = [4.0_f32, -2.0, 0.0, 0.0];
    let base_flat_cost = [0.0_f32, 0.0];
    let cand_active_cost = [0.0012_f32, 0.0];
    assert_eq!(
        compare_l0_refine_outputs(
            &base_xy,
            &base_flat_cost,
            &base_xy,
            &cand_active_cost,
            1,
            2,
            false
        ),
        CompareResult::Pass,
        "matched vectors with base_sad == 0.0 and cand_sad == 0.0012 should pass boundary check"
    );
    assert_eq!(
        compare_l0_refine_outputs(
            &base_xy,
            &cand_active_cost,
            &base_xy,
            &base_flat_cost,
            1,
            2,
            false
        ),
        CompareResult::Pass,
        "matched vectors with cand_sad == 0.0 and base_sad == 0.0012 should pass boundary check"
    );

    let cand_large_cost = [0.02_f32, 0.0];
    assert!(
        matches!(
            compare_l0_refine_outputs(&base_xy, &base_flat_cost, &base_xy, &cand_large_cost, 1, 2, false),
            CompareResult::Fail(_)
        ),
        "matched vectors with base_sad == 0.0 and cand_sad == 0.02 must still fail"
    );

    // GPU check: subtle checkerboard/gradient patches whose 14x14 L0 src_mad spans 0.000999..=0.001001
    // with non-zero L1 cost 0.025 in in_flow_l1[.. + 2].
    let client = test_gpu_client();
    let (width, height) = (128_u32, 96_u32);
    let flat = vec![0.5_f32; (width * height) as usize];
    let fixture = L0RefineFixture::new(
        &client,
        width,
        height,
        &flat,
        &flat,
        |_, _| [2.0, -1.0, 0.025],
        |_, _| [-2.0, 1.0, 0.025],
    );

    let mut l0_prev = vec![0.5_f32; (width * height) as usize];
    let mut l0_curr = vec![0.5_f32; (width * height) as usize];
    for row in 0..height {
        let tile_y = row / 16;
        for col in 0..width {
            let tile_x = col / 16;
            let patch_id = (tile_y * (width / 16) + tile_x) as i32;
            let ulp_offset = (patch_id % 17) - 8;
            let amp = f32::from_bits((0.001_f32.to_bits() as i32 + ulp_offset) as u32);
            let sign = if (row + col) % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            let grad = ((col % 16) as f32 - 7.5) * 1.0e-7;
            let idx = (row * width + col) as usize;
            l0_prev[idx] = 0.5 + sign * amp + grad;
            l0_curr[idx] = 0.5 + sign * (amp * 1.05) - grad;
        }
    }

    let packed_prev = pack_l0_unorm16x2_host(&l0_prev, width, height);
    let packed_curr = pack_l0_unorm16x2_host(&l0_curr, width, height);
    client
        .upload_into(&fixture.guides.slot(0).l0, &packed_prev)
        .expect("upload l0_prev");
    client
        .upload_into(&fixture.guides.slot(1).l0, &packed_curr)
        .expect("upload l0_curr");

    assert_all_legal_l0_candidates_pass(
        &client,
        &fixture.site(&client),
        "src_mad_threshold_boundary_128x96",
    );
}

#[test]
fn flow_l0_refine_verify_candidate_handles_out_of_tile_med_and_zero_wins() {
    let client = test_gpu_client();
    let (width, height) = (128_u32, 96_u32);
    let base = textured_frame(width, height);
    let shifted_full = bilinear_shift(&base, width, height, 4.0, -4.0);

    // Top half shifts by (4, -4); bottom half is static (0, 0).
    let mut frame1 = base.clone();
    let split_row = (height / 2) as usize;
    let split_idx = split_row * width as usize;
    frame1[..split_idx].copy_from_slice(&shifted_full[..split_idx]);

    let l1_half_y = height.div_ceil(4) / 2;
    let l1_half_x = width.div_ceil(4) / 2;
    let init_flow = |bx: u32, by: u32, sign: f32| -> [f32; 3] {
        if by >= l1_half_y {
            // Static bottom half with large outlier anchor/med forces (0, 0) win + tile reload.
            [8.0 * sign, 8.0 * sign, 0.25]
        } else if bx < l1_half_x {
            // Top-left checkerboard outliers (12, -12) surrounded by true med (4, -4) force >3 px reload.
            if (bx + by).is_multiple_of(2) {
                [12.0 * sign, -12.0 * sign, 0.25]
            } else {
                [4.0 * sign, -4.0 * sign, 0.25]
            }
        } else {
            // Top-right small offset (6, -2) surrounded by true med (4, -4) tests <=3 px in-tile med hit.
            if (bx + by).is_multiple_of(2) {
                [6.0 * sign, -2.0 * sign, 0.25]
            } else {
                [4.0 * sign, -4.0 * sign, 0.25]
            }
        }
    };

    let fixture = L0RefineFixture::new(
        &client,
        width,
        height,
        &base,
        &frame1,
        |bx, by| init_flow(bx, by, 1.0),
        |bx, by| init_flow(bx, by, -1.0),
    );
    assert_all_legal_l0_candidates_pass(
        &client,
        &fixture.site(&client),
        "out_of_tile_med_and_zero_wins_128x96",
    );
}

#[test]
fn flow_l0_refine_gain_gate_early_out_is_bit_exact_on_noisy_and_clean_blocks() {
    let client = test_gpu_client();
    let (width, height) = (128_u32, 96_u32);
    let frame0 = textured_frame(width, height);
    let frame1 = bilinear_shift(&frame0, width, height, 6.0, -3.0);
    let fixture = L0RefineFixture::new(
        &client,
        width,
        height,
        &frame0,
        &frame1,
        |bx, by| {
            if (bx + by).is_multiple_of(2) {
                [6.0, -3.0, 0.2]
            } else {
                [4.0, -4.0, 0.2]
            }
        },
        |_, _| [-4.0, 4.0, 0.2],
    );

    // Override pyramid_sigma so left half has high noise (triggering gain-gate early-out) and
    // right half has zero noise (full candidate search).
    let l1 = fixture.layout.l1();
    let sigma_len = (fixture.guides.slot(0).pyramid_sigma.bytes() as usize) / std::mem::size_of::<f32>();
    let mut sigma_words = vec![0.0_f32; sigma_len];
    for by in 0..l1.height {
        for bx in 0..l1.width {
            let idx = (by * l1.width + bx) as usize;
            sigma_words[idx] = if bx < l1.width / 2 { 0.15 } else { 0.0 };
        }
    }
    client
        .upload_into(&fixture.guides.slot(0).pyramid_sigma, &sigma_words)
        .expect("upload prev sigma");
    client
        .upload_into(&fixture.guides.slot(1).pyramid_sigma, &sigma_words)
        .expect("upload curr sigma");

    assert_all_legal_l0_candidates_pass(
        &client,
        &fixture.site(&client),
        "gain_gate_early_out_mixed_sigma_128x96",
    );
}

#[test]
fn flow_l0_refine_odd_widths_and_anchor_spreads_match_baseline() {
    let client = test_gpu_client();

    for (width, height, label) in [
        (33_u32, 17_u32, "odd_33x17"),
        (70_u32, 45_u32, "odd_70x45"),
        (333_u32, 217_u32, "odd_333x217"),
    ] {
        let mut base = textured_frame(width, height);
        // Mix flat (src_mad < 0.001) blocks inside the same 8-block workgroups as textured blocks.
        for row in 0..height {
            for col in 0..width {
                if (col / 8) % 3 == 0 {
                    base[(row * width + col) as usize] = 0.5;
                }
            }
        }
        let shifted = bilinear_shift(&base, width, height, 5.0, -2.0);

        // Regime A: anchors within +/-4 px (shared-strip path) with mixed flat/textured WGs.
        let shared_fix = L0RefineFixture::new(
            &client,
            width,
            height,
            &base,
            &shifted,
            |bx, by| {
                let dx = if bx % 2 == 0 { 1.0 } else { 2.0 };
                let dy = if by % 2 == 0 { -1.0 } else { 0.0 };
                [dx, dy, 0.25]
            },
            |bx, _| [if bx % 2 == 0 { -1.0 } else { -2.0 }, 1.0, 0.25],
        );
        assert_all_legal_l0_candidates_pass(
            &client,
            &shared_fix.site(&client),
            &format!("{label}_shared_strip_mixed_flat"),
        );

        // Regime B: anchors spread > 8 px across the WG (per-block 20x11 fallback).
        let spread_fix = L0RefineFixture::new(
            &client,
            width,
            height,
            &base,
            &shifted,
            |bx, _| [if bx % 4 == 0 { -3.0 } else { 3.0 }, 0.0, 0.25],
            |bx, _| [if bx % 4 == 0 { 3.0 } else { -3.0 }, 0.0, 0.25],
        );
        assert_all_legal_l0_candidates_pass(
            &client,
            &spread_fix.site(&client),
            &format!("{label}_wide_anchor_spread"),
        );

        // Regime C: far med/zero jump outside shared strip (exercises unscaled-u16 global fallback).
        let far_jump_fix = L0RefineFixture::new(
            &client,
            width,
            height,
            &base,
            &shifted,
            |bx, by| {
                if (bx + by) % 5 == 0 {
                    [5.0, -5.0, 0.25]
                } else {
                    [1.0, -1.0, 0.25]
                }
            },
            |bx, by| {
                if (bx + by) % 5 == 0 {
                    [-5.0, 5.0, 0.25]
                } else {
                    [-1.0, 1.0, 0.25]
                }
            },
        );
        assert_all_legal_l0_candidates_pass(
            &client,
            &far_jump_fix.site(&client),
            &format!("{label}_far_med_zero_global_fallback"),
        );
    }
}
