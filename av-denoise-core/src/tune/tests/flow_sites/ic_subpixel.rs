use super::{anime_line_frame, bilinear_shift, flat_grain_frame, limits_with, textured_frame};
use crate::gpu::WORD_BYTES;
use crate::motion::flow::guide::{ChromaInput, GuideLayout, GuideRing, build_guide_frame};
use crate::motion::flow::params::FlowParams;
use crate::motion::flow::patchmatch::PatchMatchScratch;
use crate::testing::test_gpu_client;
use crate::tune::sites::{
    FLOW_IC_SUBPIXEL,
    FlowIcSubpixelCandidate,
    FlowIcSubpixelOutputs,
    FlowIcSubpixelSite,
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

struct IcFixture {
    layout: GuideLayout,
    guides: GuideRing,
    pm_scratch: PatchMatchScratch,
    params: FlowParams,
}

impl IcFixture {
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
        let mut init_xy = vec![0.0_f32; dir_stride * 2];

        for by in 0..l1.height {
            for bx in 0..l1.width {
                let block = (by * l1.width + bx) as usize;
                let fwd = init_fwd(bx, by);
                let bwd = init_bwd(bx, by);
                init_xy[block * 2] = fwd[0];
                init_xy[block * 2 + 1] = fwd[1];
                init_xy[dir_stride + block * 2] = bwd[0];
                init_xy[dir_stride + block * 2 + 1] = bwd[1];
            }
        }

        client
            .upload_into(&pm_scratch.ping.xy, &init_xy)
            .expect("upload init flows");

        Self {
            layout,
            guides,
            pm_scratch,
            params,
        }
    }

    fn site<'a>(&'a self, client: &'a crate::gpu::GpuClient) -> FlowIcSubpixelSite<'a> {
        FlowIcSubpixelSite {
            client,
            prev_guide: self.guides.slot(0),
            curr_guide: self.guides.slot(1),
            layout: &self.layout,
            in_flows: &self.pm_scratch.ping.xy,
            out_flows: &self.pm_scratch.pong.xy,
            out_ic_active: &self.pm_scratch.pong.cost,
            dir_stride_words: self.pm_scratch.dir_stride_words(),
            params: self.params,
        }
    }
}

fn assert_all_legal_ic_candidates_pass(
    client: &crate::gpu::GpuClient,
    site: &FlowIcSubpixelSite<'_>,
    label: &str,
) {
    let limits = DeviceLimits::from_gpu_client(client);
    let candidates = fit_candidates(site, &limits).expect("fit ic candidates");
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
fn flow_ic_subpixel_legality_filters_by_subgroup_width_and_slm() {
    let client = test_gpu_client();
    let frame = textured_frame(64, 64);
    let fixture = IcFixture::new(
        &client,
        64,
        64,
        &frame,
        &frame,
        |_, _| [0.0, 0.0, 1.0],
        |_, _| [0.0, 0.0, 1.0],
    );
    let site = fixture.site(&client);
    let legality = Legality::default();

    let xe2_32k = limits_with(16, 32, 32 * 1024);
    let fitted_xe2 = fit_candidates(&site, &xe2_32k).expect("xe2 32k");
    assert_eq!(
        fitted_xe2,
        vec![
            FlowIcSubpixelCandidate::Wg64Tiled,
            FlowIcSubpixelCandidate::Sub32B4,
            FlowIcSubpixelCandidate::Sub32B8,
            FlowIcSubpixelCandidate::Sub16B8,
            FlowIcSubpixelCandidate::Sub16B16,
        ],
        "Xe2 with 32 KiB SLM should allow all 5 candidates"
    );

    let xe2_16k = limits_with(16, 32, 16 * 1024);
    let fitted_xe2_16k = fit_candidates(&site, &xe2_16k).expect("xe2 16k");
    assert_eq!(
        fitted_xe2_16k,
        vec![
            FlowIcSubpixelCandidate::Wg64Tiled,
            FlowIcSubpixelCandidate::Sub32B4,
            FlowIcSubpixelCandidate::Sub32B8,
            FlowIcSubpixelCandidate::Sub16B8,
        ],
        "16 KiB SLM must reject Sub16B16 (23,168 B)"
    );
    assert!(
        !FlowIcSubpixelCandidate::Sub16B16.fits_device(&xe2_16k, &legality),
        "fits_device must also reject Sub16B16 on 16 KiB SLM"
    );

    let wave32 = limits_with(32, 32, 32 * 1024);
    let fitted_wave32 = fit_candidates(&site, &wave32).expect("wave32");
    assert_eq!(
        fitted_wave32,
        vec![
            FlowIcSubpixelCandidate::Wg64Tiled,
            FlowIcSubpixelCandidate::Sub32B4,
            FlowIcSubpixelCandidate::Sub32B8,
        ],
        "fixed wave32 (Apple Metal / NVIDIA) must drop sub16 variants"
    );

    let wave64 = limits_with(64, 64, 64 * 1024);
    let fitted_wave64 = fit_candidates(&site, &wave64).expect("wave64");
    assert_eq!(
        fitted_wave64,
        vec![FlowIcSubpixelCandidate::Wg64Tiled],
        "wave64-only device must only allow exact baseline"
    );

    let exact_only: Vec<_> = FlowIcSubpixelCandidate::ALL
        .iter()
        .copied()
        .filter(|candidate| candidate.fidelity().class() == FidelityClass::Exact)
        .collect();
    assert_eq!(
        exact_only,
        vec![FlowIcSubpixelCandidate::Wg64Tiled],
        "deterministic mode must only permit Wg64Tiled"
    );
    assert_eq!(FlowIcSubpixelCandidate::SITE, FLOW_IC_SUBPIXEL);
}

#[test]
fn flow_ic_subpixel_verify_candidate_passes_across_workloads_and_odd_dims() {
    let client = test_gpu_client();

    for (width, height, label) in [
        (33_u32, 17_u32, "odd_33x17"),
        (70_u32, 45_u32, "odd_70x45"),
        (333_u32, 217_u32, "odd_333x217_mixed_active"),
    ] {
        let mut base = textured_frame(width, height);
        if width == 333 {
            // Top half smooth all-inactive (exercises `any_active == 0` early-out); bottom half
            // alternating 16-pixel vertical stripes (exercises mixed active/inactive subgroups
            // inside the same workgroup plus WAR `sync_cube()`).
            for row in 0..height {
                for col in 0..width {
                    let is_smooth_region = row < height / 2 || (col / 16).is_multiple_of(2);
                    if is_smooth_region {
                        base[(row * width + col) as usize] = 0.5;
                    }
                }
            }
        }
        let shifted = bilinear_shift(&base, width, height, 2.5, -0.25);
        let fixture = IcFixture::new(
            &client,
            width,
            height,
            &base,
            &shifted,
            |_, _| [2.0, 0.0, 0.125],
            |_, _| [-2.0, 0.0, 0.25],
        );
        let site = fixture.site(&client);
        assert_all_legal_ic_candidates_pass(&client, &site, label);
    }

    // Subtle sub-pixel shifts (0.25 px, 0.5 px) on textured patches verify convergence early-out
    // preserves half-pixel accuracy and passes `compare_ic_outputs`.
    let subtle0 = textured_frame(128, 96);
    for (dx, dy, label) in [
        (0.25_f32, 0.0_f32, "subtle_025px"),
        (0.5_f32, -0.5_f32, "subtle_050px"),
    ] {
        let subtle1 = bilinear_shift(&subtle0, 128, 96, dx, dy);
        let subtle_fix = IcFixture::new(
            &client,
            128,
            96,
            &subtle0,
            &subtle1,
            |_, _| [0.0, 0.0, 0.2],
            |_, _| [0.0, 0.0, 0.2],
        );
        assert_all_legal_ic_candidates_pass(&client, &subtle_fix.site(&client), label);
    }

    let textured0 = textured_frame(128, 96);
    let textured1 = bilinear_shift(&textured0, 128, 96, 2.5, 0.25);
    let textured_fix = IcFixture::new(
        &client,
        128,
        96,
        &textured0,
        &textured1,
        |_, _| [2.0, 0.0, 0.3],
        |_, _| [-2.0, 0.0, 0.4],
    );
    assert_all_legal_ic_candidates_pass(&client, &textured_fix.site(&client), "textured_128x96");

    let dark0: Vec<f32> = textured0
        .iter()
        .map(|&sample| (20.0 + sample * 4.0) / 255.0)
        .collect();
    let dark1 = bilinear_shift(&dark0, 128, 96, 1.5, -0.25);
    let dark_fix = IcFixture::new(
        &client,
        128,
        96,
        &dark0,
        &dark1,
        |_, _| [1.0, 0.0, 0.1],
        |_, _| [-1.0, 0.0, 0.2],
    );
    assert_all_legal_ic_candidates_pass(&client, &dark_fix.site(&client), "dark_low_contrast");

    let line0 = anime_line_frame(128, 96);
    let line1 = bilinear_shift(&line0, 128, 96, 0.5, 0.0);
    let line_fix = IcFixture::new(
        &client,
        128,
        96,
        &line0,
        &line1,
        |_, _| [0.0, 0.0, 0.5],
        |_, _| [0.0, 0.0, 0.5],
    );
    assert_all_legal_ic_candidates_pass(&client, &line_fix.site(&client), "anime_1px_line");

    let flat0 = flat_grain_frame(128, 96, 100);
    let flat1 = flat_grain_frame(128, 96, 200);
    let flat_fix = IcFixture::new(
        &client,
        128,
        96,
        &flat0,
        &flat1,
        |_, _| [0.0, 0.0, 0.75],
        |_, _| [0.0, 0.0, 0.75],
    );
    let flat_site = flat_fix.site(&client);
    let flat_out = flat_site.scratch_outputs().expect("flat scratch");
    flat_site
        .launch(flat_site.baseline(), &flat_out)
        .expect("launch flat baseline");
    let flat_active: Vec<f32> = client.read(&flat_out.out_ic_active).expect("read flat active");
    assert!(
        flat_active.iter().all(|&value| value == 0.0),
        "flat grain frame must have zero active IC blocks to exercise the zero-active guard"
    );
    assert_all_legal_ic_candidates_pass(&client, &flat_site, "flat_zero_active");

    // Noisy active 2D textured pan and slanted 20-deg 1D edge exercising `shrink_ic_flow_pair`
    // across all legal subgroup variants (`sigma = 6.0 / 255.0` exceeds `IC_SIGMA_FLOOR`).
    let noisy_tex0 = crate::testing::signals::noisy_field_over(&textured0, 128, 96, 6.0 / 255.0, 301);
    let noisy_tex1 = crate::testing::signals::noisy_field_over(
        &bilinear_shift(&textured0, 128, 96, 0.35, 0.25),
        128,
        96,
        6.0 / 255.0,
        302,
    );
    let noisy_tex_fix = IcFixture::new(
        &client,
        128,
        96,
        &noisy_tex0,
        &noisy_tex1,
        |_, _| [0.0, 0.0, 0.25],
        |_, _| [0.0, 0.0, 0.25],
    );
    let noisy_tex_site = noisy_tex_fix.site(&client);
    let noisy_tex_out = noisy_tex_site.scratch_outputs().expect("noisy tex scratch");
    noisy_tex_site
        .launch(noisy_tex_site.baseline(), &noisy_tex_out)
        .expect("launch noisy tex baseline");
    let noisy_tex_active: Vec<f32> = client
        .read(&noisy_tex_out.out_ic_active)
        .expect("read noisy tex active");
    assert!(
        noisy_tex_active.contains(&1.0),
        "noisy textured pan must activate IC blocks to exercise 2D shrink_ic_flow_pair"
    );
    assert_all_legal_ic_candidates_pass(&client, &noisy_tex_site, "noisy_textured_active");

    let theta = 20.0_f32.to_radians();
    let (nx, ny) = (theta.cos(), theta.sin());
    let mut slanted0 = vec![0.0_f32; 128 * 96];
    for row in 0..96_u32 {
        for col in 0..128_u32 {
            let signed_dist = (col as f32 - 64.0) * nx + (row as f32 - 48.0) * ny;
            slanted0[(row * 128 + col) as usize] = 0.25 + 0.50 * ((signed_dist + 1.0) * 0.5).clamp(0.0, 1.0);
        }
    }
    let slanted1 = bilinear_shift(&slanted0, 128, 96, 0.5 * nx, 0.5 * ny);
    let noisy_edge0 = crate::testing::signals::noisy_field_over(&slanted0, 128, 96, 6.0 / 255.0, 311);
    let noisy_edge1 = crate::testing::signals::noisy_field_over(&slanted1, 128, 96, 6.0 / 255.0, 312);
    let noisy_edge_fix = IcFixture::new(
        &client,
        128,
        96,
        &noisy_edge0,
        &noisy_edge1,
        |_, _| [0.0, 0.0, 0.25],
        |_, _| [0.0, 0.0, 0.25],
    );
    let noisy_edge_site = noisy_edge_fix.site(&client);
    let noisy_edge_out = noisy_edge_site.scratch_outputs().expect("noisy edge scratch");
    noisy_edge_site
        .launch(noisy_edge_site.baseline(), &noisy_edge_out)
        .expect("launch noisy edge baseline");
    let noisy_edge_active: Vec<f32> = client
        .read(&noisy_edge_out.out_ic_active)
        .expect("read noisy edge active");
    assert!(
        noisy_edge_active.contains(&1.0),
        "noisy slanted 1D edge must activate IC blocks to exercise 1D shrink_ic_flow_pair"
    );
    assert_all_legal_ic_candidates_pass(&client, &noisy_edge_site, "noisy_slanted_1d_active");
}

#[test]
fn flow_ic_subpixel_verify_candidate_passes_on_fractional_and_border_inputs() {
    let client = test_gpu_client();
    let (width, height) = (96_u32, 64_u32);
    let base = textured_frame(width, height);
    let shifted = bilinear_shift(&base, width, height, 1.75, -0.35);

    let fixture = IcFixture::new(
        &client,
        width,
        height,
        &base,
        &shifted,
        |bx, by| {
            let selector = (bx + by) % 4;
            match selector {
                0 => [1.999_999_9, -0.5, 0.1],
                1 => [-12.0, -12.0, 0.2],
                2 => [12.0, 12.0, 0.3],
                _ => [-0.5, 1.999_999_9, 0.4],
            }
        },
        |bx, by| {
            let selector = (bx + by) % 4;
            match selector {
                0 => [-1.999_999_9, 0.5, 0.5],
                1 => [12.0, -12.0, 0.6],
                2 => [-12.0, 12.0, 0.7],
                _ => [0.5, -1.999_999_9, 0.8],
            }
        },
    );
    let site = fixture.site(&client);
    assert_all_legal_ic_candidates_pass(&client, &site, "fractional_and_border");
}

#[test]
fn flow_ic_subpixel_verify_candidate_rejects_perturbed_outputs() {
    let client = test_gpu_client();
    let (width, height) = (96_u32, 64_u32);
    let mut frame0 = textured_frame(width, height);
    for row in (height / 2)..height {
        for col in 0..width {
            frame0[(row * width + col) as usize] = 0.5;
        }
    }
    let frame1 = bilinear_shift(&frame0, width, height, 1.25, 0.0);

    let fixture = IcFixture::new(
        &client,
        width,
        height,
        &frame0,
        &frame1,
        |_, _| [1.0, 0.0, 0.25],
        |_, _| [-1.0, 0.0, 0.5],
    );
    let site = fixture.site(&client);
    let base_out = site.scratch_outputs().expect("baseline scratch");
    site.launch(site.baseline(), &base_out).expect("launch baseline");

    let base_flows: Vec<f32> = client.read(&base_out.out_flows).expect("read base flows");
    let base_active: Vec<f32> = client.read(&base_out.out_ic_active).expect("read base active");

    let active_block = base_active
        .iter()
        .position(|&flag| flag == 1.0)
        .expect("at least one active block");
    let inactive_block = base_active
        .iter()
        .position(|&flag| flag == 0.0)
        .expect("at least one inactive block");

    let l1_blocks = (fixture.layout.l1().width * fixture.layout.l1().height) as usize;
    let dir_stride = fixture.pm_scratch.dir_stride_words() as usize;
    let flow_offset = |block_flat: usize| -> usize {
        let dir = block_flat / l1_blocks;
        let block = block_flat % l1_blocks;
        dir * dir_stride + block * 2
    };

    let make_perturbed = |flows: &[f32], active: &[f32]| -> FlowIcSubpixelOutputs {
        let out = site.scratch_outputs().expect("perturbed scratch");
        client
            .upload_into(&out.out_flows, flows)
            .expect("upload perturbed flows");
        client
            .upload_into(&out.out_ic_active, active)
            .expect("upload perturbed active");
        out
    };

    let mut active_flip = base_active.clone();
    active_flip[active_block] = 0.0;
    let flip_out = make_perturbed(&base_flows, &active_flip);
    let flip_verdict = site
        .verify_candidate(FlowIcSubpixelCandidate::Sub32B4, &base_out, &flip_out)
        .expect("verify active flip");
    assert!(
        matches!(flip_verdict, CompareResult::Fail(_)),
        "active flag flip must fail verify_candidate"
    );

    let mut inactive_perturb = base_flows.clone();
    let inactive_idx = flow_offset(inactive_block);
    inactive_perturb[inactive_idx] += 1.0e-5;
    let inactive_out = make_perturbed(&inactive_perturb, &base_active);
    let inactive_verdict = site
        .verify_candidate(FlowIcSubpixelCandidate::Sub32B4, &base_out, &inactive_out)
        .expect("verify inactive perturb");
    assert!(
        matches!(inactive_verdict, CompareResult::Fail(_)),
        "inactive block vx change must fail verify_candidate"
    );

    let mut active_perturb = base_flows.clone();
    let active_idx = flow_offset(active_block);
    active_perturb[active_idx] += 0.08;
    let active_out = make_perturbed(&active_perturb, &base_active);
    let active_verdict = site
        .verify_candidate(FlowIcSubpixelCandidate::Sub32B4, &base_out, &active_out)
        .expect("verify active perturb");
    assert!(
        matches!(active_verdict, CompareResult::Fail(_)),
        "active block +0.08 px perturbation must fail verify_candidate"
    );
}

#[test]
fn flow_ic_subpixel_hoisted_bilinear_and_integer_fast_path_cover_closed_domain_and_odd_widths() {
    let client = test_gpu_client();

    for (width, height, label) in [
        (33_u32, 17_u32, "odd_33x17"),
        (70_u32, 45_u32, "odd_70x45"),
        (333_u32, 217_u32, "odd_333x217"),
    ] {
        let base = textured_frame(width, height);
        let shifted = bilinear_shift(&base, width, height, 1.85, -0.85);
        let fixture = IcFixture::new(
            &client,
            width,
            height,
            &base,
            &shifted,
            |bx, by| match (bx + by) % 5 {
                0 => [2.0, -1.0, 0.1],
                1 => [0.25, -0.75, 0.15],
                2 => [0.75, 0.999_999_9, 0.2],
                3 => [0.999_999_9, 0.999_999_9, 0.25],
                _ => [-0.75, 0.25, 0.3],
            },
            |bx, by| match (bx + by) % 5 {
                0 => [-2.0, 1.0, 0.1],
                1 => [-0.25, 0.75, 0.15],
                2 => [-0.75, -0.999_999_9, 0.2],
                3 => [-0.999_999_9, -0.999_999_9, 0.25],
                _ => [0.75, -0.25, 0.3],
            },
        );
        assert_all_legal_ic_candidates_pass(
            &client,
            &fixture.site(&client),
            &format!("{label}_closed_domain_and_integer_fast_path"),
        );
    }
}
