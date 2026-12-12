use crate::tune::SiteCandidate;
use crate::tune::sites::Level2Candidate;

#[test]
fn level2_candidate_names_round_trip() {
    for &candidate in Level2Candidate::ALL {
        let name = candidate.name();
        let parsed = Level2Candidate::from_name(name);
        assert_eq!(parsed, Some(candidate), "{name}");
    }

    assert_eq!(Level2Candidate::baseline(), Level2Candidate::Baseline);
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
    use crate::tune::sites::{Level2Candidate, MOTION_LEVEL2, MotionLevel2Site};

    struct Level2Fixture {
        centre: GpuBuffer,
        neighbour: GpuBuffer,
        parent: GpuBuffer,
        camera: GpuBuffer,
        stats: GpuBuffer,
        vectors: GpuBuffer,
        costs: GpuBuffer,
        width: u32,
        height: u32,
    }

    impl Level2Fixture {
        fn new(
            client: &GpuClient,
            width: u32,
            height: u32,
            shift: (f64, f64),
            distinct_parents: bool,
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

            let grid = PassGrid::for_level(width, height, &LEVELS[1]);
            let parent_blocks_x = grid.blocks_x.div_ceil(2);
            let parent_blocks_y = grid.blocks_y.div_ceil(2);
            let parent_count = (parent_blocks_x * parent_blocks_y) as usize;
            let mut parent_host = vec![0_i32; parent_count * 2];
            let base_dx = shift.0.round() as i32;
            let base_dy = shift.1.round() as i32;

            for parent_y in 0..parent_blocks_y {
                for parent_x in 0..parent_blocks_x {
                    let index = (parent_y * parent_blocks_x + parent_x) as usize;
                    let offset = index * 2;
                    if distinct_parents {
                        let jitter_x = ((parent_x + parent_y) % 3) as i32 - 1;
                        let jitter_y = ((parent_x * 2 + parent_y) % 3) as i32 - 1;
                        parent_host[offset] = base_dx + jitter_x * 2;
                        parent_host[offset + 1] = base_dy + jitter_y * 2;
                    } else {
                        parent_host[offset] = base_dx;
                        parent_host[offset + 1] = base_dy;
                    }
                }
            }

            let mut camera_host = vec![0.0_f32; AFFINE_WORDS as usize];
            camera_host[0] = 1.0;
            camera_host[3] = 1.0;
            if distinct_parents {
                camera_host[4] = shift.0 as f32 + 1.0;
                camera_host[5] = shift.1 as f32 - 1.0;
            } else {
                camera_host[4] = shift.0 as f32;
                camera_host[5] = shift.1 as f32;
            }

            let mut stats_host = vec![0.0_f32; PAIR_STATS_WORDS as usize];
            stats_host[0] = 1.0e-4;
            stats_host[1] = 1.0;

            let parent = client.upload_read_only(&parent_host).expect("upload parent");
            let camera = client.upload_read_only(&camera_host).expect("upload camera");
            let stats = client.upload_read_only(&stats_host).expect("upload stats");

            let vector_bytes = grid.blocks() * 2 * WORD_BYTES;
            let cost_bytes = grid.blocks() * WORD_BYTES;
            let vectors = client.alloc(vector_bytes).expect("allocate vectors");
            let costs = client.alloc(cost_bytes).expect("allocate costs");

            Self {
                centre,
                neighbour,
                parent,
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
                starts: LevelStarts::Parent(&self.parent),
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

    fn verify_all_candidates(client: &GpuClient, fixture: &Level2Fixture, params: PassParams, label: &str) {
        let inputs = fixture.inputs(params);
        let outputs = fixture.outputs();
        let site = MotionLevel2Site::new(client, &inputs, &outputs).expect("construct motion_level2 site");

        let limits = DeviceLimits::from_gpu_client(client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

        let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
        site.launch(Level2Candidate::Baseline, &baseline_outputs)
            .expect("launch baseline");

        let candidate_outputs = site.scratch_outputs().expect("candidate scratch");

        for &candidate in &allowed {
            if candidate == Level2Candidate::Baseline {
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
    fn level2_warp32_legality_respects_plane_size() {
        let client = test_gpu_client();
        let fixture = Level2Fixture::new(&client, 64, 64, (1.0, -1.0), false, false);
        let inputs = fixture.inputs(PassParams::default());
        let outputs = fixture.outputs();
        let site = MotionLevel2Site::new(&client, &inputs, &outputs).expect("construct site");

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
        assert_eq!(allowed_w32.len(), Level2Candidate::ALL.len());

        let allowed_intel = legal_candidates(&site, &intel_sub32, &legality).expect("intel");
        assert_eq!(allowed_intel, vec![Level2Candidate::Baseline]);

        let allowed_w64 = legal_candidates(&site, &wave64_only, &legality).expect("wave64");
        assert_eq!(allowed_w64, vec![Level2Candidate::Baseline]);
    }

    #[test]
    fn level2_candidates_match_baseline_across_sizes_motion_and_ties() {
        let client = test_gpu_client();
        let params = PassParams::default();

        let non_multiple_distinct = Level2Fixture::new(&client, 137, 83, (2.0, -3.0), true, false);
        verify_all_candidates(&client, &non_multiple_distinct, params, "137x83 distinct motion");

        let non_multiple_static = Level2Fixture::new(&client, 137, 83, (0.0, 0.0), false, false);
        verify_all_candidates(&client, &non_multiple_static, params, "137x83 identical static");

        let aligned_motion = Level2Fixture::new(&client, 256, 144, (-2.0, 1.0), true, false);
        verify_all_candidates(&client, &aligned_motion, params, "256x144 distinct motion");

        let flat_tie = Level2Fixture::new(&client, 137, 83, (1.0, -1.0), true, true);
        verify_all_candidates(&client, &flat_tie, params, "137x83 flat tie-break");
    }

    #[test]
    fn level2_selector_override_and_tune_site_smoke() {
        let client = test_gpu_client();
        let fixture = Level2Fixture::new(&client, 137, 83, (2.0, -1.0), true, false);
        let inputs = fixture.inputs(PassParams::default());
        let outputs = fixture.outputs();
        let site = MotionLevel2Site::new(&client, &inputs, &outputs).expect("construct site");

        let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
        site.launch(Level2Candidate::Baseline, &baseline_outputs)
            .expect("launch baseline");

        let real_outputs = site.real_outputs();
        let limits = DeviceLimits::from_gpu_client(&client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

        for &candidate in &allowed {
            let plan = KernelPlan::baseline().with_site(MOTION_LEVEL2, candidate.name());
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
