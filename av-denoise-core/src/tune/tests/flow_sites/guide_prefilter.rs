use super::{flat_grain_frame, limits_with, textured_frame};
use crate::gpu::GpuBuffer;
use crate::motion::flow::guide::{GuideLayout, GuideRing};
use crate::testing::test_gpu_client;
use crate::tune::sites::{
    FLOW_GUIDE_PREFILTER,
    FlowGuidePrefilterCandidate,
    FlowGuidePrefilterOutputs,
    FlowGuidePrefilterSite,
};
use crate::tune::{CompareResult, DeviceLimits, FidelityClass, SiteCandidate, VariantSite, fit_candidates};

struct PrefilterFixture {
    layout: GuideLayout,
    input: GpuBuffer,
    guides: GuideRing,
}

impl PrefilterFixture {
    fn new(client: &crate::gpu::GpuClient, width: u32, height: u32, frame: &[f32]) -> Self {
        let layout = GuideLayout::new(width, height);
        let input = client.upload(frame).expect("upload input frame");
        let guides = GuideRing::new(client, &layout, false).expect("guide ring");

        Self {
            layout,
            input,
            guides,
        }
    }

    fn site<'a>(&'a self, client: &'a crate::gpu::GpuClient) -> FlowGuidePrefilterSite<'a> {
        FlowGuidePrefilterSite {
            client,
            input_plane: &self.input,
            input_offset: 0,
            layout: &self.layout,
            slot: self.guides.slot(0),
        }
    }
}

fn dark_step_frame(width: u32, height: u32) -> Vec<f32> {
    let mut data = Vec::with_capacity((width * height) as usize);

    for row in 0..height {
        for col in 0..width {
            let value = if col < width / 2 && row < height / 2 {
                18.0 / 255.0
            } else {
                35.0 / 255.0
            };
            data.push(value);
        }
    }

    data
}

fn ar1_grain_frame(width: u32, height: u32, seed_offset: u32) -> Vec<f32> {
    let white = flat_grain_frame(width, height, seed_offset);
    let mut out = vec![0.5_f32; (width * height) as usize];

    for row in 0..height as usize {
        let mut prev = 0.0_f32;

        for col in 0..width as usize {
            let idx = row * width as usize + col;
            let sample = 0.65 * prev + 0.35 * (white[idx] - 0.5);
            prev = sample;
            out[idx] = (0.5 + sample * 2.0).clamp(0.0, 1.0);
        }
    }

    out
}

fn assert_all_legal_prefilter_candidates_pass(
    client: &crate::gpu::GpuClient,
    site: &FlowGuidePrefilterSite<'_>,
    label: &str,
) {
    let limits = DeviceLimits::from_gpu_client(client);
    let candidates = fit_candidates(site, &limits).expect("fit prefilter candidates");
    let baseline = site.baseline();
    let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
    site.launch(baseline, &baseline_outputs).expect("launch baseline");
    let base_planes = site.read_planes(&baseline_outputs).expect("read baseline planes");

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

        if matches!(
            candidate,
            FlowGuidePrefilterCandidate::Wg16x8 | FlowGuidePrefilterCandidate::Wg16x16Subhist
        ) {
            let cand_planes = site
                .read_planes(&candidate_outputs)
                .expect("read exact candidate planes");
            assert_eq!(
                base_planes.len(),
                cand_planes.len(),
                "{label}: {} plane count mismatch",
                candidate.name()
            );

            for (plane_idx, (base_plane, cand_plane)) in
                base_planes.iter().zip(cand_planes.iter()).enumerate()
            {
                let identical = base_plane
                    .iter()
                    .zip(cand_plane.iter())
                    .all(|(left, right)| left.to_bits() == right.to_bits());
                assert!(
                    identical,
                    "{label}: exact candidate {} differed on plane {plane_idx}",
                    candidate.name()
                );
            }
        }
    }
}

#[test]
fn flow_guide_prefilter_deterministic_filters_out_subl1() {
    let client = test_gpu_client();
    let frame = textured_frame(64, 64);
    let fixture = PrefilterFixture::new(&client, 64, 64, &frame);
    let site = fixture.site(&client);

    let plane8 = limits_with(8, 32, 16 * 1024);
    let fitted_plane8 = fit_candidates(&site, &plane8).expect("plane_size_min = 8");
    assert_eq!(
        fitted_plane8,
        vec![
            FlowGuidePrefilterCandidate::Wg16x16,
            FlowGuidePrefilterCandidate::Wg16x8,
            FlowGuidePrefilterCandidate::Wg16x16Subhist,
        ],
        "plane_size_min = 8 must drop Wg16x16Subl1"
    );

    let plane16 = limits_with(16, 32, 16 * 1024);
    let fitted_plane16 = fit_candidates(&site, &plane16).expect("plane_size_min = 16");
    assert_eq!(
        fitted_plane16,
        vec![
            FlowGuidePrefilterCandidate::Wg16x16,
            FlowGuidePrefilterCandidate::Wg16x8,
            FlowGuidePrefilterCandidate::Wg16x16Subhist,
            FlowGuidePrefilterCandidate::Wg16x16Subl1,
        ],
        "plane_size_min = 16 must allow all 4 prefilter candidates"
    );

    let exact_only: Vec<_> = FlowGuidePrefilterCandidate::ALL
        .iter()
        .copied()
        .filter(|candidate| candidate.fidelity().class() == FidelityClass::Exact)
        .collect();
    assert_eq!(
        exact_only,
        vec![
            FlowGuidePrefilterCandidate::Wg16x16,
            FlowGuidePrefilterCandidate::Wg16x8,
            FlowGuidePrefilterCandidate::Wg16x16Subhist,
        ],
        "deterministic mode must keep Wg16x16, Wg16x8, and Wg16x16Subhist while filtering out Wg16x16Subl1"
    );
    assert_eq!(FlowGuidePrefilterCandidate::SITE, FLOW_GUIDE_PREFILTER);
}

#[test]
fn flow_guide_prefilter_verify_candidate_passes_across_dark_flat_grain_and_odd_dims() {
    let client = test_gpu_client();

    let cases: [(&str, u32, u32, Vec<f32>); 6] = [
        ("dark_step_128x96", 128, 96, dark_step_frame(128, 96)),
        ("flat_128x96", 128, 96, vec![0.5_f32; 128 * 96]),
        ("ar1_grain_128x96", 128, 96, ar1_grain_frame(128, 96, 42)),
        ("textured_128x96", 128, 96, textured_frame(128, 96)),
        ("odd_33x17", 33, 17, textured_frame(33, 17)),
        ("odd_70x45", 70, 45, textured_frame(70, 45)),
    ];

    for (label, width, height, frame) in cases {
        let fixture = PrefilterFixture::new(&client, width, height, &frame);
        assert_all_legal_prefilter_candidates_pass(&client, &fixture.site(&client), label);
    }
}

#[test]
fn flow_guide_prefilter_verify_candidate_rejects_perturbed_outputs() {
    let client = test_gpu_client();
    let (width, height) = (128_u32, 96_u32);
    let frame = textured_frame(width, height);
    let fixture = PrefilterFixture::new(&client, width, height, &frame);
    let site = fixture.site(&client);

    let base_out = site.scratch_outputs().expect("baseline scratch");
    site.launch(site.baseline(), &base_out).expect("launch baseline");

    let base_l0: Vec<u32> = client.read(&base_out.l0).expect("read base l0");
    let base_luma: Vec<f32> = client.read(&base_out.pyramid_luma).expect("read base luma");
    let base_sigma: Vec<f32> = client.read(&base_out.pyramid_sigma).expect("read base sigma");

    let make_perturbed = |l0: &[u32], luma: &[f32], sigma: &[f32]| -> FlowGuidePrefilterOutputs {
        let out = site.scratch_outputs().expect("perturbed scratch");
        client.upload_into(&out.l0, l0).expect("upload perturbed l0");
        client
            .upload_into(&out.pyramid_luma, luma)
            .expect("upload perturbed luma");
        client
            .upload_into(&out.pyramid_sigma, sigma)
            .expect("upload perturbed sigma");
        out
    };

    // Perturbing l0 by 1 LSB must fail because l0 must be bit-identical even for Subl1.
    let mut bad_l0 = base_l0.clone();
    bad_l0[0] ^= 1;
    let bad_l0_out = make_perturbed(&bad_l0, &base_luma, &base_sigma);
    let l0_verdict = site
        .verify_candidate(FlowGuidePrefilterCandidate::Wg16x16Subl1, &base_out, &bad_l0_out)
        .expect("verify perturbed l0");
    assert!(
        matches!(l0_verdict, CompareResult::Fail(_)),
        "l0 perturbation by 1 LSB must fail verify_candidate"
    );

    // Perturbing pyramid_luma by 1e-3 must fail.
    let mut bad_luma = base_luma.clone();
    bad_luma[0] += 1.0e-3;
    let bad_luma_out = make_perturbed(&base_l0, &bad_luma, &base_sigma);
    let luma_verdict = site
        .verify_candidate(
            FlowGuidePrefilterCandidate::Wg16x16Subl1,
            &base_out,
            &bad_luma_out,
        )
        .expect("verify perturbed luma");
    assert!(
        matches!(luma_verdict, CompareResult::Fail(_)),
        "pyramid_luma perturbation by 1e-3 must fail verify_candidate"
    );

    // Perturbing > 0.5% of pyramid_sigma L1 tiles by 1e-3 must fail.
    let l1 = fixture.layout.l1();
    let l1_count = (l1.width * l1.height) as usize;
    let excessive = l1_count / 200 + 2;
    let mut bad_sigma = base_sigma.clone();
    for value in bad_sigma.iter_mut().take(excessive) {
        *value += 1.0e-3;
    }
    let bad_sigma_out = make_perturbed(&base_l0, &base_luma, &bad_sigma);
    let sigma_verdict = site
        .verify_candidate(
            FlowGuidePrefilterCandidate::Wg16x16Subl1,
            &base_out,
            &bad_sigma_out,
        )
        .expect("verify perturbed sigma");
    assert!(
        matches!(sigma_verdict, CompareResult::Fail(_)),
        "pyramid_sigma perturbation above 0.5% of tiles must fail verify_candidate"
    );
}

#[test]
fn flow_guide_prefilter_nonzero_input_offset_matches_zero_offset_bit_exact() {
    let client = test_gpu_client();
    let limits = DeviceLimits::from_gpu_client(&client);
    let (width, height) = (133_u32, 91_u32);
    let frame = textured_frame(width, height);
    let frame_len = frame.len();
    let input_offset = (frame_len * 2 + 17) as u32;

    let mut ring = vec![0.123_f32; input_offset as usize + frame_len + 31];
    ring[input_offset as usize..input_offset as usize + frame_len].copy_from_slice(&frame);

    let layout = GuideLayout::new(width, height);
    let guides = GuideRing::new(&client, &layout, false).expect("guide ring");
    let standalone_buf = client.upload(&frame).expect("upload standalone");
    let ring_buf = client.upload(&ring).expect("upload ring");

    let zero_site = FlowGuidePrefilterSite {
        client: &client,
        input_plane: &standalone_buf,
        input_offset: 0,
        layout: &layout,
        slot: guides.slot(0),
    };
    let offset_site = FlowGuidePrefilterSite {
        client: &client,
        input_plane: &ring_buf,
        input_offset,
        layout: &layout,
        slot: guides.slot(0),
    };

    let candidates = fit_candidates(&zero_site, &limits).expect("fit prefilter candidates");
    let zero_out = zero_site.scratch_outputs().expect("zero scratch");
    let offset_out = offset_site.scratch_outputs().expect("offset scratch");

    for candidate in candidates {
        zero_site.clear_outputs(&zero_out).expect("clear zero");
        offset_site.clear_outputs(&offset_out).expect("clear offset");
        zero_site.launch(candidate, &zero_out).expect("launch zero");
        offset_site.launch(candidate, &offset_out).expect("launch offset");

        let l0_zero: Vec<u32> = client.read(&zero_out.l0).expect("read l0 zero");
        let l0_off: Vec<u32> = client.read(&offset_out.l0).expect("read l0 offset");
        let luma_zero: Vec<f32> = client.read(&zero_out.pyramid_luma).expect("read luma zero");
        let luma_off: Vec<f32> = client.read(&offset_out.pyramid_luma).expect("read luma offset");
        let sigma_zero: Vec<f32> = client.read(&zero_out.pyramid_sigma).expect("read sigma zero");
        let sigma_off: Vec<f32> = client.read(&offset_out.pyramid_sigma).expect("read sigma offset");

        assert_eq!(
            l0_zero,
            l0_off,
            "candidate {} l0 mismatch for non-zero input_offset",
            candidate.name()
        );
        assert_eq!(
            luma_zero.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            luma_off.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "candidate {} pyramid_luma mismatch for non-zero input_offset",
            candidate.name()
        );
        assert_eq!(
            sigma_zero.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            sigma_off.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "candidate {} pyramid_sigma mismatch for non-zero input_offset",
            candidate.name()
        );
    }
}
