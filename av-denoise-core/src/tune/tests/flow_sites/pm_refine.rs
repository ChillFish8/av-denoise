use super::{bilinear_shift, limits_with, textured_frame};
use crate::engine::SampleFormat;
use crate::gpu::WORD_BYTES;
use crate::motion::Subsampling;
use crate::motion::flow::guide::{ChromaInput, GuideLayout, GuideRing, build_guide_frame};
use crate::motion::flow::params::FlowParams;
use crate::motion::flow::patchmatch::PatchMatchScratch;
use crate::testing::test_gpu_client;
use crate::tune::sites::{FLOW_PM_REFINE, FlowPmRefineCandidate, FlowPmRefineSite, flow_pm_refine_key};
use crate::tune::{
    CompareResult,
    DeviceLimits,
    FidelityClass,
    Legality,
    SiteCandidate,
    VariantSite,
    fit_candidates,
};

struct PmRefineFixture {
    layout: GuideLayout,
    guides: GuideRing,
    pm_scratch: PatchMatchScratch,
    placeholder: crate::gpu::GpuBuffer,
    has_chroma: bool,
    params: FlowParams,
}

impl PmRefineFixture {
    fn new(
        client: &crate::gpu::GpuClient,
        width: u32,
        height: u32,
        frame0: &[f32],
        frame1: &[f32],
        has_chroma: bool,
    ) -> Self {
        let layout = GuideLayout::new(width, height);
        let guides = GuideRing::new(client, &layout, has_chroma).expect("guide ring");
        let placeholder = client.alloc(WORD_BYTES).expect("placeholder");
        let pm_scratch = PatchMatchScratch::new(client, &layout).expect("pm scratch");
        let params = FlowParams::default();

        let buf0 = client.upload(frame0).expect("upload f0");
        let buf1 = client.upload(frame1).expect("upload f1");

        if has_chroma {
            let cw = width.div_ceil(2);
            let ch = height.div_ceil(2);
            let u0 = textured_frame(cw, ch);
            let v0 = bilinear_shift(&u0, cw, ch, 1.0, -1.0);
            let u1 = bilinear_shift(&u0, cw, ch, 3.0, -1.5);
            let v1 = bilinear_shift(&v0, cw, ch, 3.0, -1.5);
            let u0_buf = client.upload(&u0).expect("upload u0");
            let v0_buf = client.upload(&v0).expect("upload v0");
            let u1_buf = client.upload(&u1).expect("upload u1");
            let v1_buf = client.upload(&v1).expect("upload v1");

            let subsampling = Subsampling {
                shift_x: 1,
                shift_y: 1,
            };
            build_guide_frame(
                client,
                &buf0,
                0,
                None,
                &layout,
                &guides,
                ChromaInput::Planes {
                    cb: &u0_buf,
                    cr: &v0_buf,
                    format: SampleFormat::F32,
                    subsampling,
                },
                &placeholder,
                params.census_tau_min,
                params.census_tau_scale,
            )
            .expect("guide 0 chroma");
            build_guide_frame(
                client,
                &buf1,
                1,
                Some(0),
                &layout,
                &guides,
                ChromaInput::Planes {
                    cb: &u1_buf,
                    cr: &v1_buf,
                    format: SampleFormat::F32,
                    subsampling,
                },
                &placeholder,
                params.census_tau_min,
                params.census_tau_scale,
            )
            .expect("guide 1 chroma");
        } else {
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
            .expect("guide 0 luma");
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
            .expect("guide 1 luma");
        }

        let l1 = layout.l1();
        let dir_stride = pm_scratch.dir_stride_words() as usize;
        let cost_stride = pm_scratch.cost_dir_stride_words() as usize;
        let mut init_xy = vec![0.0_f32; dir_stride * 2];
        let mut init_cost = vec![0.0_f32; cost_stride * 2];

        for by in 0..l1.height {
            for bx in 0..l1.width {
                let block = (by * l1.width + bx) as usize;
                let vx = if (bx + by) % 2 == 0 { 1.0_f32 } else { 2.0_f32 };
                let vy = if bx % 3 == 0 { -1.0_f32 } else { 0.0_f32 };
                init_xy[block * 2] = vx;
                init_xy[block * 2 + 1] = vy;
                init_cost[block] = 0.25;
                init_xy[dir_stride + block * 2] = -vx;
                init_xy[dir_stride + block * 2 + 1] = -vy;
                init_cost[cost_stride + block] = 0.30;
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
            placeholder,
            has_chroma,
            params,
        }
    }

    fn site<'a>(&'a self, client: &'a crate::gpu::GpuClient, iter_flags: u32) -> FlowPmRefineSite<'a> {
        FlowPmRefineSite {
            client,
            prev_guide: self.guides.slot(0),
            curr_guide: self.guides.slot(1),
            layout: &self.layout,
            in_flows: &self.pm_scratch.ping,
            out_flows: &self.pm_scratch.pong,
            dir_stride_words: self.pm_scratch.dir_stride_words(),
            frame_idx: 1,
            iter_flags,
            params: self.params,
            has_chroma: self.has_chroma,
            placeholder: &self.placeholder,
        }
    }
}

#[test]
fn flow_pm_refine_legality_and_key_shape() {
    let client = test_gpu_client();
    let frame = textured_frame(64, 64);
    let fixture = PmRefineFixture::new(&client, 64, 64, &frame, &frame, false);
    let site = fixture.site(&client, 0);
    let legality = Legality::default();

    let limits = limits_with(16, 32, 0);
    let fitted = fit_candidates(&site, &limits).expect("fit pm_refine candidates");
    assert_eq!(
        fitted,
        vec![
            FlowPmRefineCandidate::Wg16x16,
            FlowPmRefineCandidate::Wg32x8,
            FlowPmRefineCandidate::Wg8x8,
        ],
        "zero-SLM device must allow all 3 FlowPmRefineCandidate variants"
    );

    for &candidate in FlowPmRefineCandidate::ALL {
        assert!(
            candidate.fits_device(&limits, &legality),
            "candidate {} should fit standard limits",
            candidate.name()
        );
        assert_eq!(
            candidate.fidelity().class(),
            FidelityClass::Exact,
            "candidate {} must be exact",
            candidate.name()
        );
    }

    let l1 = fixture.layout.l1();
    assert_eq!(site.key(), flow_pm_refine_key(l1.width, l1.height, false));
    assert_ne!(
        flow_pm_refine_key(l1.width, l1.height, false),
        flow_pm_refine_key(l1.width, l1.height, true),
        "luma and chroma site keys must differ"
    );
    assert_eq!(FlowPmRefineCandidate::SITE, FLOW_PM_REFINE);
}

#[test]
fn flow_pm_refine_verify_candidate_passes_for_luma_and_chroma() {
    let client = test_gpu_client();
    let limits = DeviceLimits::from_gpu_client(&client);

    for (width, height, label) in [(128_u32, 96_u32, "128x96"), (33_u32, 17_u32, "odd_33x17")] {
        let base = textured_frame(width, height);
        let shifted = bilinear_shift(&base, width, height, 6.0, -3.0);

        for has_chroma in [false, true] {
            let fixture = PmRefineFixture::new(&client, width, height, &base, &shifted, has_chroma);
            for iter_flags in [0_u32, 0b11_u32] {
                let site = fixture.site(&client, iter_flags);
                let candidates = fit_candidates(&site, &limits).expect("fit pm_refine");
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
                        "{label} has_chroma={has_chroma} iter_flags={iter_flags}: candidate {} failed exact bit-identity: {verdict:?}",
                        candidate.name()
                    );
                }
            }
        }
    }
}

#[test]
fn flow_pm_refine_verify_candidate_rejects_corrupted_output() {
    let client = test_gpu_client();
    let base = textured_frame(64, 64);
    let shifted = bilinear_shift(&base, 64, 64, 4.0, -2.0);
    let fixture = PmRefineFixture::new(&client, 64, 64, &base, &shifted, false);
    let site = fixture.site(&client, 0);

    let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
    site.launch(FlowPmRefineCandidate::Wg16x16, &baseline_outputs)
        .expect("launch baseline");

    let corrupted_outputs = site.scratch_outputs().expect("corrupted scratch");
    site.launch(FlowPmRefineCandidate::Wg32x8, &corrupted_outputs)
        .expect("launch candidate");
    let mut data: Vec<f32> = client.read(&corrupted_outputs.xy).expect("read candidate");
    data[0] += 1.0;
    client
        .upload_into(&corrupted_outputs.xy, &data)
        .expect("upload corrupted");

    let verdict = site
        .verify_candidate(
            FlowPmRefineCandidate::Wg32x8,
            &baseline_outputs,
            &corrupted_outputs,
        )
        .expect("verify corrupted");
    assert!(
        matches!(verdict, CompareResult::Fail(_)),
        "exact site must reject corrupted candidate output, got {verdict:?}"
    );
}
