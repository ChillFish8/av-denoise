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

fn limits_with(plane_min: u32, plane_max: u32, max_shared_bytes: usize) -> DeviceLimits {
    DeviceLimits {
        max_shared_bytes,
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 64),
        plane_size_min: plane_min,
        plane_size_max: plane_max,
        compute_units: Some(64),
        f16_buffer: true,
        f16_arithmetic: true,
    }
}

fn bilinear_shift(plane: &[f32], width: u32, height: u32, dx: f32, dy: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; (width * height) as usize];

    for row in 0..height {
        for col in 0..width {
            let src_x = (col as f32 - dx).clamp(0.0, (width - 1) as f32);
            let src_y = (row as f32 - dy).clamp(0.0, (height - 1) as f32);
            let x0 = src_x.floor() as u32;
            let y0 = src_y.floor() as u32;
            let x1 = (x0 + 1).min(width - 1);
            let y1 = (y0 + 1).min(height - 1);
            let frac_x = src_x - x0 as f32;
            let frac_y = src_y - y0 as f32;
            let v00 = plane[(y0 * width + x0) as usize];
            let v10 = plane[(y0 * width + x1) as usize];
            let v01 = plane[(y1 * width + x0) as usize];
            let v11 = plane[(y1 * width + x1) as usize];
            let top = v00 + (v10 - v00) * frac_x;
            let bot = v01 + (v11 - v01) * frac_x;
            out[(row * width + col) as usize] = top + (bot - top) * frac_y;
        }
    }

    out
}

fn textured_frame(width: u32, height: u32) -> Vec<f32> {
    let mut data = Vec::with_capacity((width * height) as usize);

    for row in 0..height {
        let row_f = row as f32;
        let checker_y = (row / 16) & 1;

        for col in 0..width {
            let col_f = col as f32;
            let waves = 0.20 * (col_f * 0.25).sin() * (row_f * 0.21).cos()
                + 0.14 * (col_f * 0.41 + row_f * 0.31).cos();
            let checker = if ((col / 16) & 1) ^ checker_y == 0 {
                0.10
            } else {
                -0.10
            };
            let sample = (0.5 + waves + checker).clamp(0.0, 1.0);
            data.push(sample);
        }
    }

    data
}

fn flat_grain_frame(width: u32, height: u32, seed_offset: u32) -> Vec<f32> {
    let mut data = Vec::with_capacity((width * height) as usize);

    for idx in 0..(width * height) {
        let seed = idx.wrapping_add(seed_offset);
        let hash = seed
            .wrapping_mul(2_654_435_761)
            .wrapping_add(seed.wrapping_mul(340_573_321));
        let noise = (hash as f32 / u32::MAX as f32 - 0.5) * (8.0 / 255.0);
        data.push((0.5 + noise).clamp(0.0, 1.0));
    }

    data
}

fn anime_line_frame(width: u32, height: u32) -> Vec<f32> {
    let mut data = vec![0.75_f32; (width * height) as usize];

    for row in 0..height {
        for col in (12..width).step_by(24) {
            data[(row * width + col) as usize] = 0.08;
        }
    }

    data
}

struct IcFixture {
    layout: GuideLayout,
    guides: GuideRing,
    pm_scratch: PatchMatchScratch,
    ic_active: crate::gpu::GpuBuffer,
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
        let l1_blocks = (l1.width * l1.height) as usize;
        let dir_stride = pm_scratch.dir_stride_words() as usize;
        let mut init_data = vec![0.0_f32; dir_stride * 2];

        for by in 0..l1.height {
            for bx in 0..l1.width {
                let block = (by * l1.width + bx) as usize;
                let fwd = init_fwd(bx, by);
                let bwd = init_bwd(bx, by);
                init_data[block * 3] = fwd[0];
                init_data[block * 3 + 1] = fwd[1];
                init_data[block * 3 + 2] = fwd[2];
                init_data[dir_stride + block * 3] = bwd[0];
                init_data[dir_stride + block * 3 + 1] = bwd[1];
                init_data[dir_stride + block * 3 + 2] = bwd[2];
            }
        }

        client
            .upload_into(&pm_scratch.ping, &init_data)
            .expect("upload init flows");

        let ic_active = client
            .alloc((l1_blocks * 2) as u64 * WORD_BYTES)
            .expect("alloc ic_active");

        Self {
            layout,
            guides,
            pm_scratch,
            ic_active,
            params,
        }
    }

    fn site<'a>(&'a self, client: &'a crate::gpu::GpuClient) -> FlowIcSubpixelSite<'a> {
        FlowIcSubpixelSite {
            client,
            prev_guide: self.guides.slot(0),
            curr_guide: self.guides.slot(1),
            layout: &self.layout,
            in_flows: &self.pm_scratch.ping,
            out_flows: &self.pm_scratch.pong,
            out_ic_active: &self.ic_active,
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
        "16 KiB SLM must reject Sub16B16 (23,104 B)"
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

    for (width, height, label) in [(33_u32, 17_u32, "odd_33x17"), (70_u32, 45_u32, "odd_70x45")] {
        let base = textured_frame(width, height);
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
    // Top half textured (active IC), bottom half flat (inactive IC).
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
        dir * dir_stride + block * 3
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

    // Flip one `out_ic_active` entry.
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

    // Perturb `prev_cost` by 1 ULP.
    let mut cost_perturb = base_flows.clone();
    let cost_idx = flow_offset(active_block) + 2;
    cost_perturb[cost_idx] = f32::from_bits(cost_perturb[cost_idx].to_bits() + 1);
    let cost_out = make_perturbed(&cost_perturb, &base_active);
    let cost_verdict = site
        .verify_candidate(FlowIcSubpixelCandidate::Sub32B4, &base_out, &cost_out)
        .expect("verify cost perturb");
    assert!(
        matches!(cost_verdict, CompareResult::Fail(_)),
        "prev_cost 1-ULP change must fail verify_candidate"
    );

    // Perturb an inactive block's `vx`.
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

    // Perturb an active block's `vx` by +0.08 px (> 0.05 px max_epe).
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
