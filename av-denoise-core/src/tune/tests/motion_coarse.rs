use crate::tune::SiteCandidate;
use crate::tune::sites::CoarseCandidate;

#[test]
fn coarse_candidate_names_round_trip() {
    for &candidate in CoarseCandidate::ALL {
        let name = candidate.name();
        let parsed = CoarseCandidate::from_name(name);
        assert_eq!(parsed, Some(candidate), "{name}");
    }

    assert_eq!(CoarseCandidate::baseline(), CoarseCandidate::Baseline);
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

    use crate::gpu::{GpuBuffer, GpuClient, WORD_BYTES};
    use crate::motion::AFFINE_WORDS;
    use crate::motion::pass::grid::PassGrid;
    use crate::motion::pass::params::{COARSE, COARSE_SCALE, COARSE_STEP, LevelSpec, PassParams};
    use crate::motion::pass::ring::PAIR_STATS_WORDS;
    use crate::motion::pass::search::{LevelInputs, LevelOutputs, LevelStarts};
    use crate::motion::pass::tests::fixtures::fbm_frames_at;
    use crate::testing::test_gpu_client;
    use crate::tune::sites::{CoarseCandidate, MOTION_COARSE, MotionCoarseSite};

    struct CoarseFixture {
        centre: GpuBuffer,
        neighbour: GpuBuffer,
        camera: GpuBuffer,
        stats: GpuBuffer,
        vectors: GpuBuffer,
        costs: GpuBuffer,
        width: u32,
        height: u32,
        level: LevelSpec,
    }

    impl CoarseFixture {
        fn new(
            client: &GpuClient,
            width: u32,
            height: u32,
            level: LevelSpec,
            shift: (f64, f64),
            camera_coarse_shift: (f32, f32),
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

            let scale = COARSE_SCALE as f32;
            let mut camera_host = vec![0.0_f32; AFFINE_WORDS as usize];
            camera_host[0] = 1.0;
            camera_host[3] = 1.0;
            camera_host[4] = camera_coarse_shift.0 * scale;
            camera_host[5] = camera_coarse_shift.1 * scale;

            let mut stats_host = vec![0.0_f32; PAIR_STATS_WORDS as usize];
            stats_host[0] = 1.0e-4;
            stats_host[1] = 1.0;

            let camera = client.upload_read_only(&camera_host).expect("upload camera");
            let stats = client.upload_read_only(&stats_host).expect("upload stats");

            let grid = PassGrid::for_level(width, height, &level);
            let vector_bytes = grid.blocks() * 2 * WORD_BYTES;
            let cost_bytes = grid.blocks() * WORD_BYTES;
            let vectors = client.alloc(vector_bytes).expect("allocate vectors");
            let costs = client.alloc(cost_bytes).expect("allocate costs");

            Self {
                centre,
                neighbour,
                camera,
                stats,
                vectors,
                costs,
                width,
                height,
                level,
            }
        }

        fn inputs(&self, params: PassParams) -> LevelInputs<'_> {
            LevelInputs {
                centre: &self.centre,
                neighbour: &self.neighbour,
                starts: LevelStarts::Coarse,
                camera: &self.camera,
                camera_index: 0,
                guide_stats: self.stats.whole(),
                width: self.width,
                height: self.height,
                params,
            }
        }

        fn outputs(&self) -> LevelOutputs<'_> {
            LevelOutputs {
                vectors: self.vectors.whole(),
                costs: self.costs.whole(),
            }
        }
    }

    fn verify_all_candidates(client: &GpuClient, fixture: &CoarseFixture, params: PassParams, label: &str) {
        let inputs = fixture.inputs(params);
        let outputs = fixture.outputs();
        let site = MotionCoarseSite::new(client, &fixture.level, &inputs, &outputs)
            .expect("construct motion_coarse site");

        let limits = DeviceLimits::from_gpu_client(client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

        let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
        site.launch(CoarseCandidate::Baseline, &baseline_outputs)
            .expect("launch baseline");

        let candidate_outputs = site.scratch_outputs().expect("candidate scratch");

        for &candidate in &allowed {
            if candidate == CoarseCandidate::Baseline {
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
    fn coarse_legality_respects_plane_size_f16_and_radius() {
        let client = test_gpu_client();
        let params = PassParams::default();

        let warp32_f16 = DeviceLimits {
            plane_size_min: 32,
            plane_size_max: 32,
            max_shared_bytes: 49_152,
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 64),
            compute_units: Some(20),
            f16_buffer: true,
            f16_arithmetic: true,
        };
        let warp32_no_f16 = DeviceLimits {
            f16_arithmetic: false,
            ..warp32_f16
        };
        let wave64 = DeviceLimits {
            plane_size_min: 64,
            plane_size_max: 64,
            ..warp32_f16
        };
        let legality = Legality::default();
        let no_f16_legality = Legality {
            f16_search: false,
            ..Legality::default()
        };

        let fixture_r24 = CoarseFixture::new(&client, 64, 64, COARSE, (0.0, 0.0), (0.0, 0.0), false);
        let inputs_r24 = fixture_r24.inputs(params);
        let outputs_r24 = fixture_r24.outputs();
        let site_r24 = MotionCoarseSite::new(&client, &COARSE, &inputs_r24, &outputs_r24).expect("site r24");

        let allowed_r24 = legal_candidates(&site_r24, &warp32_f16, &legality).expect("r24 all");
        assert_eq!(allowed_r24.len(), CoarseCandidate::ALL.len());

        let allowed_r24_no_f16 =
            legal_candidates(&site_r24, &warp32_no_f16, &legality).expect("r24 no f16 hw");
        assert_eq!(
            allowed_r24_no_f16,
            vec![CoarseCandidate::Baseline, CoarseCandidate::Warp32F32G5T128]
        );

        let allowed_r24_legality_off =
            legal_candidates(&site_r24, &warp32_f16, &no_f16_legality).expect("r24 f16 off");
        assert_eq!(
            allowed_r24_legality_off,
            vec![CoarseCandidate::Baseline, CoarseCandidate::Warp32F32G5T128]
        );

        let allowed_r24_wave64 = legal_candidates(&site_r24, &wave64, &legality).expect("r24 wave64");
        assert_eq!(allowed_r24_wave64, vec![CoarseCandidate::Baseline]);

        let fixture_r12 = CoarseFixture::new(&client, 64, 64, COARSE_STEP, (0.0, 0.0), (0.0, 0.0), false);
        let inputs_r12 = fixture_r12.inputs(params);
        let outputs_r12 = fixture_r12.outputs();
        let site_r12 =
            MotionCoarseSite::new(&client, &COARSE_STEP, &inputs_r12, &outputs_r12).expect("site r12");

        let allowed_r12 = legal_candidates(&site_r12, &warp32_f16, &legality).expect("r12 all");
        assert!(!allowed_r12.contains(&CoarseCandidate::Warp32F32G5T128));
        assert_eq!(allowed_r12.len(), CoarseCandidate::ALL.len() - 1);
    }

    #[test]
    fn coarse_candidates_match_baseline_across_radii_cameras_and_sizes() {
        let client = test_gpu_client();
        let params = PassParams::default();

        // radius = 24, non-multiple dimensions, zero camera (distinct == 1)
        let r24_zero_cam = CoarseFixture::new(&client, 137, 83, COARSE, (3.0, -2.0), (0.0, 0.0), false);
        verify_all_candidates(&client, &r24_zero_cam, params, "r24 137x83 zero camera");

        // radius = 24, odd non-zero camera (distinct == 2, exercises odd kx and split_axis tails)
        let r24_odd_cam = CoarseFixture::new(&client, 137, 83, COARSE, (-5.0, 4.0), (-3.0, 3.0), false);
        verify_all_candidates(&client, &r24_odd_cam, params, "r24 137x83 odd camera");

        // radius = 24, 1080p coarse grid (480x270), even non-zero camera
        let r24_480 = CoarseFixture::new(&client, 480, 270, COARSE, (6.0, -4.0), (4.0, -2.0), false);
        verify_all_candidates(&client, &r24_480, params, "r24 480x270 camera");

        // radius = 12 (COARSE_STEP), zero camera (distinct == 1)
        let r12_zero_cam = CoarseFixture::new(&client, 137, 83, COARSE_STEP, (-2.0, 3.0), (0.0, 0.0), false);
        verify_all_candidates(&client, &r12_zero_cam, params, "r12 137x83 zero camera");

        // radius = 12 (COARSE_STEP), odd non-zero camera (distinct == 2, split_axis tails)
        let r12_odd_cam = CoarseFixture::new(&client, 137, 83, COARSE_STEP, (5.0, -3.0), (3.0, -1.0), false);
        verify_all_candidates(&client, &r12_odd_cam, params, "r12 137x83 odd camera");

        // radius = 12, 480x270
        let r12_480 = CoarseFixture::new(&client, 480, 270, COARSE_STEP, (-4.0, 2.0), (-2.0, 4.0), false);
        verify_all_candidates(&client, &r12_480, params, "r12 480x270 camera");

        // Flat tie-break test with exact energy cancellation
        let flat_tie = CoarseFixture::new(&client, 137, 83, COARSE, (0.0, 0.0), (3.0, -2.0), true);
        verify_all_candidates(&client, &flat_tie, params, "r24 137x83 flat tie-break");
    }

    #[test]
    fn coarse_selector_override_and_tune_site_smoke() {
        let client = test_gpu_client();
        let fixture = CoarseFixture::new(&client, 137, 83, COARSE, (3.0, -2.0), (3.0, -1.0), false);
        let inputs = fixture.inputs(PassParams::default());
        let outputs = fixture.outputs();
        let site = MotionCoarseSite::new(&client, &COARSE, &inputs, &outputs).expect("construct site");

        let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
        site.launch(CoarseCandidate::Baseline, &baseline_outputs)
            .expect("launch baseline");

        let real_outputs = site.real_outputs();
        let limits = DeviceLimits::from_gpu_client(&client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

        for &candidate in &allowed {
            let plan = KernelPlan::baseline().with_site(MOTION_COARSE, candidate.name());
            let kernels = EngineKernels {
                plan,
                ..EngineKernels::default()
            };
            let selector = KernelSelector::new(&client, kernels);

            site.clear_outputs(&real_outputs).expect("clear before selector");
            selector.run(&site).expect("selector run");

            let verdict = site
                .verify_candidate(candidate, &baseline_outputs, &real_outputs)
                .expect("verify selector override");
            assert!(
                matches!(verdict, CompareResult::Pass),
                "selector override {} failed: {verdict:?}",
                candidate.name(),
            );
        }

        let decide = DecideLimits {
            min_samples: 2,
            ..DecideLimits::default()
        };
        let ranking = tune_site(&site, PriorityTable::neutral(), SearchMode::Exhaustive, &decide)
            .expect("tune_site smoke");
        assert_eq!(ranking.candidates.len(), allowed.len());
    }
}
