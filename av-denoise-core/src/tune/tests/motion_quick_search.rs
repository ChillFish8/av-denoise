use crate::tune::SiteCandidate;
use crate::tune::sites::QuickSearchCandidate;

#[test]
fn quick_search_candidate_names_round_trip() {
    for &candidate in QuickSearchCandidate::ALL {
        let name = candidate.name();
        let parsed = QuickSearchCandidate::from_name(name);
        assert_eq!(parsed, Some(candidate), "{name}");
    }

    assert_eq!(QuickSearchCandidate::baseline(), QuickSearchCandidate::Baseline);
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
mod gpu {
    use av_gpu_client::tune::{
        CompareResult,
        DecideLimits,
        DeviceLimits,
        EngineKernels,
        KernelPlan,
        KernelSelector,
        Legality,
        PriorityTable,
        SearchMode,
        SiteCandidate,
        VariantSite,
        legal_candidates,
        tune_site,
    };

    use crate::gpu::{GpuBuffer, GpuClient};
    use crate::motion::AFFINE_WORDS;
    use crate::motion::pass::constants::POOLED_WORDS;
    use crate::motion::pass::grid::PassGrid;
    use crate::motion::pass::stats::{QUICK_LEVEL, QuickInputs, StatsScratch};
    use crate::motion::pass::tests::fixtures::fbm_frames_at;
    use crate::testing::test_gpu_client;
    use crate::tune::sites::{MOTION_QUICK_SEARCH, MotionQuickSearchSite, QuickSearchCandidate};

    struct QuickSearchFixture {
        centre: GpuBuffer,
        neighbour: GpuBuffer,
        camera: GpuBuffer,
        pooled: GpuBuffer,
        scratch: StatsScratch,
        width: u32,
        height: u32,
    }

    impl QuickSearchFixture {
        fn new(
            client: &GpuClient,
            width: u32,
            height: u32,
            shift: (f64, f64),
            camera_shift: (f32, f32),
            pooled_flag: f32,
            flat_guides: bool,
        ) -> Self {
            let (centre_host, neighbour_host) = if flat_guides {
                let len = (width * height) as usize;
                (vec![0.5_f32; len], vec![0.5_f32; len])
            } else {
                let frames = fbm_frames_at(width, height, &[(0.0, 0.0), shift]);
                (frames[0].samples.clone(), frames[1].samples.clone())
            };

            let centre = client
                .upload_read_only(&centre_host)
                .expect("upload centre guide");
            let neighbour = client
                .upload_read_only(&neighbour_host)
                .expect("upload neighbour guide");

            let mut camera_host = vec![0.0_f32; AFFINE_WORDS as usize];
            camera_host[0] = 1.0;
            camera_host[3] = 1.0;
            camera_host[4] = camera_shift.0;
            camera_host[5] = camera_shift.1;

            let mut pooled_host = [0.0_f32; POOLED_WORDS as usize];
            pooled_host[2] = pooled_flag;

            let camera = client.upload_read_only(&camera_host).expect("upload camera");
            let pooled = client.upload_read_only(&pooled_host).expect("upload pooled");
            let scratch = StatsScratch::new(client, width, height, 256).expect("allocate stats scratch");

            Self {
                centre,
                neighbour,
                camera,
                pooled,
                scratch,
                width,
                height,
            }
        }

        fn inputs(&self) -> QuickInputs<'_> {
            QuickInputs {
                centre: &self.centre,
                neighbour: &self.neighbour,
                camera: &self.camera,
                camera_index: 0,
                width: self.width,
                height: self.height,
                quantile: 0.25,
            }
        }
    }

    fn verify_all_candidates(client: &GpuClient, fixture: &QuickSearchFixture, label: &str) {
        let inputs = fixture.inputs();
        let site = MotionQuickSearchSite::new(client, &inputs, &fixture.scratch, &fixture.pooled);

        let limits = DeviceLimits::from_gpu_client(client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

        let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
        site.launch(QuickSearchCandidate::Baseline, &baseline_outputs)
            .expect("launch baseline");

        let candidate_outputs = site.scratch_outputs().expect("candidate scratch");

        for &candidate in &allowed {
            if candidate == QuickSearchCandidate::Baseline {
                continue;
            }

            site.clear_outputs(&candidate_outputs)
                .expect("clear candidate scratch");
            site.launch(candidate, &candidate_outputs)
                .expect("launch candidate");

            let verdict = site
                .verify_candidate(candidate, &baseline_outputs, &candidate_outputs)
                .expect("verify candidate");

            assert!(
                matches!(verdict, CompareResult::Pass),
                "candidate {} failed parity ({label}): {verdict:?}",
                candidate.name(),
            );
        }
    }

    #[test]
    fn quick_search_warp32_legality_respects_plane_size() {
        let client = test_gpu_client();
        let fixture = QuickSearchFixture::new(&client, 64, 64, (1.0, -1.0), (1.0, -1.0), 0.0, false);
        let inputs = fixture.inputs();
        let site = MotionQuickSearchSite::new(&client, &inputs, &fixture.scratch, &fixture.pooled);

        let warp32 = DeviceLimits {
            plane_size_min: 32,
            plane_size_max: 32,
            max_shared_bytes: 49_152,
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 64),
            compute_units: Some(20),
            f16_buffer: true,
            f16_arithmetic: true,
        };
        let intel_sub32 = DeviceLimits {
            plane_size_min: 16,
            plane_size_max: 32,
            ..warp32
        };
        let wave64_only = DeviceLimits {
            plane_size_min: 64,
            plane_size_max: 64,
            ..warp32
        };
        let legality = Legality::default();

        let allowed_w32 = legal_candidates(&site, &warp32, &legality).expect("warp32");
        assert_eq!(allowed_w32.len(), QuickSearchCandidate::ALL.len());

        let allowed_intel = legal_candidates(&site, &intel_sub32, &legality).expect("intel");
        assert_eq!(allowed_intel, vec![QuickSearchCandidate::Baseline]);

        let allowed_w64 = legal_candidates(&site, &wave64_only, &legality).expect("wave64");
        assert_eq!(allowed_w64, vec![QuickSearchCandidate::Baseline]);
    }

    #[test]
    fn quick_search_candidates_match_baseline_across_sizes_and_motion() {
        let client = test_gpu_client();

        let non_multiple_motion =
            QuickSearchFixture::new(&client, 137, 83, (2.0, -3.0), (1.0, -2.0), 0.0, false);
        verify_all_candidates(&client, &non_multiple_motion, "137x83 non-zero camera motion");

        let non_multiple_static =
            QuickSearchFixture::new(&client, 137, 83, (0.0, 0.0), (0.0, 0.0), 0.0, false);
        verify_all_candidates(&client, &non_multiple_static, "137x83 zero camera motion");

        let aligned_motion = QuickSearchFixture::new(&client, 256, 144, (-2.0, 1.0), (-1.0, 2.0), 0.0, false);
        verify_all_candidates(&client, &aligned_motion, "256x144 non-zero camera motion");

        let flat_guides = QuickSearchFixture::new(&client, 137, 83, (0.0, 0.0), (0.0, 0.0), 0.0, true);
        verify_all_candidates(&client, &flat_guides, "137x83 flat guides");
    }

    #[test]
    fn quick_search_pooled_flag_skips_real_launch_but_tunes_active_search() {
        let client = test_gpu_client();
        let width = 137;
        let height = 83;
        let fixture = QuickSearchFixture::new(&client, width, height, (2.0, -1.0), (0.0, 0.0), 1.0, false);
        let inputs = fixture.inputs();
        let site = MotionQuickSearchSite::new(&client, &inputs, &fixture.scratch, &fixture.pooled);

        let grid = PassGrid::for_level(width, height, &QUICK_LEVEL);
        let block_count = grid.blocks() as usize;
        let sentinel = vec![42.5_f32; block_count];
        client
            .write_small(&fixture.scratch.block_values, &sentinel)
            .expect("seed sentinel block values");

        let limits = DeviceLimits::from_gpu_client(&client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

        let real_outputs = site.real_outputs();
        for &candidate in &allowed {
            site.launch(candidate, &real_outputs)
                .expect("launch real with pooled=1.0");
            let planes = site.read_planes(&real_outputs).expect("read real outputs");
            assert_eq!(
                planes[0],
                sentinel,
                "candidate {} wrote real outputs despite pooled[2] == 1.0",
                candidate.name(),
            );
        }

        let baseline_scratch = site.scratch_outputs().expect("baseline scratch");
        site.launch(QuickSearchCandidate::Baseline, &baseline_scratch)
            .expect("launch baseline scratch");
        let baseline_planes = site
            .read_planes(&baseline_scratch)
            .expect("read baseline scratch");
        let any_nonzero = baseline_planes[0].iter().any(|&value| value > 0.0);
        assert!(
            any_nonzero,
            "scratch launch must run active search even when pooled[2] == 1.0"
        );

        let candidate_scratch = site.scratch_outputs().expect("candidate scratch");
        for &candidate in &allowed {
            if candidate == QuickSearchCandidate::Baseline {
                continue;
            }

            site.clear_outputs(&candidate_scratch)
                .expect("clear candidate scratch");
            site.launch(candidate, &candidate_scratch)
                .expect("launch candidate scratch");
            let verdict = site
                .verify_candidate(candidate, &baseline_scratch, &candidate_scratch)
                .expect("verify candidate scratch");
            assert!(
                matches!(verdict, CompareResult::Pass),
                "candidate {} failed active scratch parity under pooled=1.0: {verdict:?}",
                candidate.name(),
            );
        }
    }

    #[test]
    fn quick_search_selector_override_and_tune_site_smoke() {
        let client = test_gpu_client();
        let fixture = QuickSearchFixture::new(&client, 137, 83, (2.0, -1.0), (1.0, -1.0), 0.0, false);
        let inputs = fixture.inputs();
        let site = MotionQuickSearchSite::new(&client, &inputs, &fixture.scratch, &fixture.pooled);

        let limits = DeviceLimits::from_gpu_client(&client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

        let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
        site.launch(QuickSearchCandidate::Baseline, &baseline_outputs)
            .expect("launch baseline");

        let real_outputs = site.real_outputs();

        for &candidate in &allowed {
            let plan = KernelPlan::baseline().with_site(MOTION_QUICK_SEARCH, candidate.name());
            let kernels = EngineKernels {
                plan,
                ..EngineKernels::default()
            };
            let selector = KernelSelector::new(&client, kernels);

            site.clear_outputs(&real_outputs).expect("clear real outputs");
            selector.run(&site).expect("run selected quick search candidate");

            let verdict = site
                .verify_candidate(candidate, &baseline_outputs, &real_outputs)
                .expect("verify selector run");
            assert!(
                matches!(verdict, CompareResult::Pass),
                "selector candidate {} failed verification: {verdict:?}",
                candidate.name(),
            );
        }

        let decide = DecideLimits {
            min_samples: 2,
            ..DecideLimits::default()
        };
        let ranking = tune_site(&site, PriorityTable::neutral(), SearchMode::Exhaustive, &decide)
            .expect("tune_site smoke");

        assert_eq!(site.key().site(), MOTION_QUICK_SEARCH);
        assert_eq!(ranking.candidates.len(), allowed.len());
    }
}
