use crate::tune::SiteCandidate;
use crate::tune::sites::Level1Candidate;

#[test]
fn level1_candidate_names_round_trip() {
    for &candidate in Level1Candidate::ALL {
        let name = candidate.name();
        let parsed = Level1Candidate::from_name(name);
        assert_eq!(parsed, Some(candidate), "{name}");
    }

    assert_eq!(Level1Candidate::baseline(), Level1Candidate::Baseline);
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
    use crate::motion::pass::params::{LEVELS, PassParams};
    use crate::motion::pass::ring::PAIR_STATS_WORDS;
    use crate::motion::pass::search::{LevelInputs, LevelOutputs, LevelStarts};
    use crate::motion::pass::tests::fixtures::fbm_frames_at;
    use crate::testing::test_gpu_client;
    use crate::tune::sites::{Level1Candidate, MOTION_LEVEL1, MotionLevel1Site};

    struct Level1Fixture {
        centre: GpuBuffer,
        neighbour: GpuBuffer,
        coarse: GpuBuffer,
        seeds: Option<GpuBuffer>,
        camera: GpuBuffer,
        stats: GpuBuffer,
        vectors: GpuBuffer,
        costs: GpuBuffer,
        width: u32,
        height: u32,
    }

    impl Level1Fixture {
        fn new(
            client: &GpuClient,
            width: u32,
            height: u32,
            shift: (f64, f64),
            seeded: bool,
            affine_skew: f32,
        ) -> Self {
            let frames = fbm_frames_at(width, height, &[(0.0, 0.0), shift]);
            let centre = client
                .upload_read_only(&frames[0].samples)
                .expect("upload centre guide");
            let neighbour = client
                .upload_read_only(&frames[1].samples)
                .expect("upload neighbour guide");

            let grid = PassGrid::for_level(width, height, &LEVELS[0]);
            let parent_blocks_x = grid.blocks_x.div_ceil(2);
            let parent_blocks_y = grid.blocks_y.div_ceil(2);
            let parent_count = (parent_blocks_x * parent_blocks_y) as usize;
            let mut coarse_host = vec![0_i32; parent_count * 2];
            let coarse_dx = (shift.0 / 4.0).round() as i32;
            let coarse_dy = (shift.1 / 4.0).round() as i32;

            for parent_y in 0..parent_blocks_y {
                for parent_x in 0..parent_blocks_x {
                    let index = (parent_y * parent_blocks_x + parent_x) as usize;
                    let offset = index * 2;
                    let jitter_x = ((parent_x + parent_y) % 3) as i32 - 1;
                    let jitter_y = ((parent_x * 2 + parent_y) % 3) as i32 - 1;
                    coarse_host[offset] = coarse_dx + jitter_x;
                    coarse_host[offset + 1] = coarse_dy + jitter_y;
                }
            }

            let seeds = if seeded {
                let blocks = grid.blocks() as usize;
                let mut seed_host = vec![0_i32; blocks * 2];
                let base_dx = shift.0.round() as i32;
                let base_dy = shift.1.round() as i32;
                for block in 0..blocks {
                    let offset = block * 2;
                    let delta_x = ((block % 5) as i32) - 2;
                    let delta_y = (((block / 3) % 5) as i32) - 2;
                    seed_host[offset] = base_dx + delta_x;
                    seed_host[offset + 1] = base_dy + delta_y;
                }

                let uploaded = client.upload_read_only(&seed_host).expect("upload seeds");
                Some(uploaded)
            } else {
                None
            };

            let mut camera_host = vec![0.0_f32; AFFINE_WORDS as usize];
            camera_host[0] = 1.0;
            camera_host[1] = affine_skew;
            camera_host[2] = -affine_skew;
            camera_host[3] = 1.0;
            camera_host[4] = shift.0 as f32 + 1.5;
            camera_host[5] = shift.1 as f32 - 1.5;

            let mut stats_host = vec![0.0_f32; PAIR_STATS_WORDS as usize];
            stats_host[0] = 1.0e-4;
            stats_host[1] = 1.0;

            let coarse = client.upload_read_only(&coarse_host).expect("upload coarse");
            let camera = client.upload_read_only(&camera_host).expect("upload camera");
            let stats = client.upload_read_only(&stats_host).expect("upload stats");

            let vector_bytes = grid.blocks() * 2 * WORD_BYTES;
            let cost_bytes = grid.blocks() * WORD_BYTES;
            let vectors = client.alloc(vector_bytes).expect("allocate vectors");
            let costs = client.alloc(cost_bytes).expect("allocate costs");

            Self {
                centre,
                neighbour,
                coarse,
                seeds,
                camera,
                stats,
                vectors,
                costs,
                width,
                height,
            }
        }

        fn inputs(&self, params: PassParams) -> LevelInputs<'_> {
            LevelInputs {
                centre: &self.centre,
                neighbour: &self.neighbour,
                starts: LevelStarts::Camera {
                    seeds: self.seeds.as_ref(),
                    coarse: Some(&self.coarse),
                },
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

    fn verify_all_candidates(client: &GpuClient, fixture: &Level1Fixture, params: PassParams, label: &str) {
        let inputs = fixture.inputs(params);
        let outputs = fixture.outputs();
        let site = MotionLevel1Site::new(client, &inputs, &outputs).expect("construct motion_level1 site");

        let limits = DeviceLimits::from_gpu_client(client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

        let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
        site.launch(Level1Candidate::Baseline, &baseline_outputs)
            .expect("launch baseline");

        let candidate_outputs = site.scratch_outputs().expect("candidate scratch");

        for &candidate in &allowed {
            if candidate == Level1Candidate::Baseline {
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
    fn level1_legality_respects_warp32_and_f16_support() {
        let client = test_gpu_client();
        let fixture = Level1Fixture::new(&client, 128, 128, (3.0, -2.0), false, 0.0);
        let inputs = fixture.inputs(PassParams::default());
        let outputs = fixture.outputs();
        let site_f16 = MotionLevel1Site::new(&client, &inputs, &outputs)
            .expect("construct site")
            .with_default_f16(true);
        let site_f32 = MotionLevel1Site::new(&client, &inputs, &outputs)
            .expect("construct site")
            .with_default_f16(false);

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
        let no_f16 = DeviceLimits {
            f16_buffer: false,
            f16_arithmetic: false,
            ..warp32
        };
        let legality = Legality::default();
        let no_f16_legality = Legality {
            f16_search: false,
            ..Legality::default()
        };

        let allowed_f16 = legal_candidates(&site_f16, &warp32, &legality).expect("warp32 f16");
        assert_eq!(allowed_f16.len(), Level1Candidate::ALL.len());

        let allowed_f32_default =
            legal_candidates(&site_f32, &warp32, &legality).expect("warp32 f32 default");
        assert!(!allowed_f32_default.contains(&Level1Candidate::F32_128));
        assert!(allowed_f32_default.contains(&Level1Candidate::Warp32F32_256));

        let allowed_no_f16_legality =
            legal_candidates(&site_f16, &warp32, &no_f16_legality).expect("no f16 legality");
        assert!(!allowed_no_f16_legality.contains(&Level1Candidate::Warp32F16_256));
        assert!(allowed_no_f16_legality.contains(&Level1Candidate::F32_128));

        let allowed_no_f16_hw = legal_candidates(&site_f32, &no_f16, &legality).expect("no f16 hw");
        assert!(!allowed_no_f16_hw.contains(&Level1Candidate::Warp32F16_256));

        let allowed_intel = legal_candidates(&site_f16, &intel_sub32, &legality).expect("intel");
        assert_eq!(
            allowed_intel,
            vec![Level1Candidate::Baseline, Level1Candidate::F32_128]
        );

        let allowed_w64 = legal_candidates(&site_f16, &wave64_only, &legality).expect("wave64");
        assert_eq!(
            allowed_w64,
            vec![Level1Candidate::Baseline, Level1Candidate::F32_128]
        );
    }

    #[test]
    fn level1_candidates_match_baseline_unseeded_and_seeded() {
        let client = test_gpu_client();
        let params = PassParams::default();

        let non_multiple_unseeded = Level1Fixture::new(&client, 137, 83, (5.0, -4.0), false, 0.002);
        verify_all_candidates(&client, &non_multiple_unseeded, params, "137x83 unseeded");

        let non_multiple_seeded = Level1Fixture::new(&client, 137, 83, (5.0, -4.0), true, 0.002);
        verify_all_candidates(&client, &non_multiple_seeded, params, "137x83 seeded");

        let medium_unseeded = Level1Fixture::new(&client, 256, 144, (-6.0, 3.0), false, 0.001);
        verify_all_candidates(&client, &medium_unseeded, params, "256x144 unseeded");

        let medium_seeded = Level1Fixture::new(&client, 320, 180, (7.0, 5.0), true, -0.001);
        verify_all_candidates(&client, &medium_seeded, params, "320x180 seeded");
    }

    #[test]
    fn level1_f32_128_passes_against_f16_baseline_on_1080p() {
        let client = test_gpu_client();
        let params = PassParams::default();

        for seeded in [false, true] {
            let fixture = Level1Fixture::new(&client, 1920, 1080, (6.0, -5.0), seeded, 0.0005);
            let inputs = fixture.inputs(params);
            let outputs = fixture.outputs();
            let site = MotionLevel1Site::new(&client, &inputs, &outputs).expect("construct 1080p site");

            let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
            site.launch(Level1Candidate::Baseline, &baseline_outputs)
                .expect("launch baseline");

            let limits = DeviceLimits::from_gpu_client(&client);
            let legality = Legality::default();
            let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

            if client.properties().supports_f16 {
                assert!(
                    allowed.contains(&Level1Candidate::F32_128),
                    "F32_128 must be legal when baseline uses f16"
                );
            }

            let candidate_outputs = site.scratch_outputs().expect("candidate scratch");
            for &candidate in &allowed {
                if candidate == Level1Candidate::Baseline {
                    continue;
                }

                site.clear_outputs(&candidate_outputs)
                    .expect("clear candidate scratch");
                site.launch(candidate, &candidate_outputs)
                    .expect("launch candidate");

                let verdict = site
                    .verify_candidate(candidate, &baseline_outputs, &candidate_outputs)
                    .expect("verify 1080p candidate");
                assert!(
                    matches!(verdict, CompareResult::Pass),
                    "1080p candidate {} (seeded={seeded}) failed parity: {verdict:?}",
                    candidate.name(),
                );
            }
        }
    }

    #[test]
    fn level1_selector_override_and_tune_site_smoke() {
        let client = test_gpu_client();
        let fixture = Level1Fixture::new(&client, 256, 144, (4.0, -3.0), true, 0.001);
        let inputs = fixture.inputs(PassParams::default());
        let outputs = fixture.outputs();
        let site = MotionLevel1Site::new(&client, &inputs, &outputs).expect("construct site");

        let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
        site.launch(Level1Candidate::Baseline, &baseline_outputs)
            .expect("launch baseline");

        let real_outputs = site.real_outputs();
        let limits = DeviceLimits::from_gpu_client(&client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

        for &candidate in &allowed {
            let plan = KernelPlan::baseline().with_site(MOTION_LEVEL1, candidate.name());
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
