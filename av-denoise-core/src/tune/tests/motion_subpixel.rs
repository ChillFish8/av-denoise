use crate::tune::SiteCandidate;
use crate::tune::sites::SubpixelCandidate;

#[test]
fn subpixel_candidate_names_round_trip() {
    for &candidate in SubpixelCandidate::ALL {
        let name = candidate.name();
        let parsed = SubpixelCandidate::from_name(name);
        assert_eq!(parsed, Some(candidate), "{name}");
    }

    assert_eq!(SubpixelCandidate::baseline(), SubpixelCandidate::Baseline);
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
    use crate::motion::pass::PassRingBuffers;
    use crate::motion::pass::fine::FineInputs;
    use crate::motion::pass::grid::PassGrid;
    use crate::motion::pass::params::{FINE, PassParams};
    use crate::motion::pass::ring::{PAIR_STATS_WORDS, RingLayout};
    use crate::motion::pass::tests::fixtures::fbm_frames_at;
    use crate::motion::tests::gpu_align;
    use crate::testing::test_gpu_client;
    use crate::tune::sites::{MOTION_SUBPIXEL, MotionSubpixelSite, SubpixelCandidate};

    const CENTRE_SLOT: u32 = 0;
    const LAG: i32 = 1;
    const LEVEL3_V_WORD: usize = 2;
    const LEVEL3_AREA_WORD: usize = 3;

    struct SubpixelFixture {
        centre: GpuBuffer,
        neighbour: GpuBuffer,
        parent: GpuBuffer,
        vectors: GpuBuffer,
        offsets: GpuBuffer,
        costs: GpuBuffer,
        stats: GpuBuffer,
        layout: RingLayout,
        width: u32,
        height: u32,
    }

    impl SubpixelFixture {
        fn new(client: &GpuClient, width: u32, height: u32, shift: (f64, f64)) -> Self {
            let frames = fbm_frames_at(width, height, &[(0.0, 0.0), shift]);
            let centre = client
                .upload_read_only(&frames[0].samples)
                .expect("upload centre guide");
            let neighbour = client
                .upload_read_only(&frames[1].samples)
                .expect("upload neighbour guide");
            let parent = client
                .alloc(u64::from(width * height) * WORD_BYTES)
                .expect("allocate parent placeholder");

            let grid = PassGrid::for_level(width, height, &FINE);
            let align = gpu_align(client);
            let layout = RingLayout::new(&grid, 1, 1, align);

            let vector_words = (layout.vector_bytes() / WORD_BYTES) as usize;
            let mut vectors_host = vec![0_i32; vector_words];
            let slice_start = layout.vector_offset(CENTRE_SLOT, LAG) / size_of::<i32>();
            let base_dx = shift.0.round() as i32;
            let base_dy = shift.1.round() as i32;

            for block_y in 0..grid.blocks_y {
                for block_x in 0..grid.blocks_x {
                    let block_index = (block_y * grid.blocks_x + block_x) as usize;
                    let offset = slice_start + block_index * 2;
                    let on_edge_region = block_x >= grid.blocks_x / 2 && block_y >= grid.blocks_y / 2;
                    if on_edge_region {
                        vectors_host[offset] = base_dx + 4;
                        vectors_host[offset + 1] = base_dy - 3;
                    } else {
                        vectors_host[offset] = base_dx;
                        vectors_host[offset + 1] = base_dy;
                    }
                }
            }

            let stats_words = (layout.stats_bytes() / WORD_BYTES) as usize;
            let mut stats_host = vec![0.0_f32; stats_words];
            let stats_start = layout.stats_offset(CENTRE_SLOT, LAG) / size_of::<f32>();
            stats_host[stats_start + LEVEL3_V_WORD] = 1.0e-4;
            stats_host[stats_start + LEVEL3_AREA_WORD] = 1.0;

            let vectors = client.upload_read_only(&vectors_host).expect("upload vectors");
            let offsets = client.alloc(layout.vector_bytes()).expect("allocate offsets");
            let costs = client.alloc(layout.cost_bytes()).expect("allocate costs");
            let stats = client.upload_read_only(&stats_host).expect("upload stats");

            Self {
                centre,
                neighbour,
                parent,
                vectors,
                offsets,
                costs,
                stats,
                layout,
                width,
                height,
            }
        }

        fn ring_buffers(&self) -> PassRingBuffers<'_> {
            PassRingBuffers {
                vectors: &self.vectors,
                offsets: &self.offsets,
                confidence: &self.costs,
                stats: &self.stats,
                layout: &self.layout,
            }
        }

        fn stats_range(&self) -> crate::gpu::BufferRange<'_> {
            let offset = self.layout.stats_offset(CENTRE_SLOT, LAG) as u64;
            let bytes = PAIR_STATS_WORDS * WORD_BYTES;

            self.stats.range(offset, bytes)
        }

        fn fine_inputs(&self, params: PassParams) -> FineInputs<'_> {
            FineInputs {
                parent: &self.parent,
                centre: &self.centre,
                neighbour: &self.neighbour,
                width: self.width,
                height: self.height,
                params,
            }
        }
    }

    fn verify_all_candidates(
        client: &GpuClient,
        fixture: &SubpixelFixture,
        params: PassParams,
        cell_aligned: bool,
    ) {
        let ring = fixture.ring_buffers();
        let inputs = fixture.fine_inputs(params);
        let stats = fixture.stats_range();
        let site = MotionSubpixelSite::new(client, &inputs, &ring, stats, CENTRE_SLOT, LAG, cell_aligned)
            .expect("construct motion_subpixel site");

        let limits = DeviceLimits::from_gpu_client(client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

        let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
        site.launch(SubpixelCandidate::Baseline, &baseline_outputs)
            .expect("launch baseline");

        let candidate_outputs = site.scratch_outputs().expect("candidate scratch");

        for &candidate in &allowed {
            if candidate == SubpixelCandidate::Baseline {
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
                "candidate {} failed parity (aligned={cell_aligned}, rounds={}, clip={}): {verdict:?}",
                candidate.name(),
                params.lk_rounds,
                params.lk_clip,
            );
        }
    }

    #[test]
    fn subpixel_warp32_legality_respects_plane_size() {
        let client = test_gpu_client();
        let fixture = SubpixelFixture::new(&client, 64, 64, (0.35, -0.25));
        let ring = fixture.ring_buffers();
        let inputs = fixture.fine_inputs(PassParams::default());
        let stats = fixture.stats_range();
        let site = MotionSubpixelSite::new(&client, &inputs, &ring, stats, CENTRE_SLOT, LAG, true)
            .expect("construct site");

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
        assert_eq!(allowed_w32.len(), SubpixelCandidate::ALL.len());

        let allowed_intel = legal_candidates(&site, &intel_sub32, &legality).expect("intel");
        assert_eq!(allowed_intel, vec![SubpixelCandidate::Baseline]);

        let allowed_w64 = legal_candidates(&site, &wave64_only, &legality).expect("wave64");
        assert_eq!(allowed_w64, vec![SubpixelCandidate::Baseline]);
    }

    #[test]
    fn subpixel_candidates_match_baseline_across_modes_and_edges() {
        let client = test_gpu_client();
        let fixture = SubpixelFixture::new(&client, 137, 83, (0.37, -0.41));

        let default_params = PassParams {
            lk_rounds: 4,
            lk_clip: 1.5,
            ..PassParams::default()
        };
        verify_all_candidates(&client, &fixture, default_params, true);
        verify_all_candidates(&client, &fixture, default_params, false);

        let zero_rounds = PassParams {
            lk_rounds: 0,
            ..default_params
        };
        verify_all_candidates(&client, &fixture, zero_rounds, true);

        let global_resample = PassParams {
            lk_rounds: 4,
            lk_clip: 2.5,
            ..PassParams::default()
        };
        verify_all_candidates(&client, &fixture, global_resample, true);
        verify_all_candidates(&client, &fixture, global_resample, false);
    }

    #[test]
    fn subpixel_selector_override_and_tune_site_smoke() {
        let client = test_gpu_client();
        let fixture = SubpixelFixture::new(&client, 137, 83, (0.35, -0.25));
        let ring = fixture.ring_buffers();
        let inputs = fixture.fine_inputs(PassParams::default());
        let stats = fixture.stats_range();
        let site = MotionSubpixelSite::new(&client, &inputs, &ring, stats, CENTRE_SLOT, LAG, true)
            .expect("construct site");

        let real_outputs = site.real_outputs();
        site.clear_outputs(&real_outputs).expect("clear real outputs");
        site.launch(SubpixelCandidate::Baseline, &real_outputs)
            .expect("launch baseline");
        let expected_planes = site.read_planes(&real_outputs).expect("read baseline planes");

        let limits = DeviceLimits::from_gpu_client(&client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

        for &candidate in &allowed {
            let plan = KernelPlan::baseline().with_site(MOTION_SUBPIXEL, candidate.name());
            let kernels = EngineKernels {
                plan,
                ..EngineKernels::default()
            };
            let selector = KernelSelector::new(&client, kernels);

            site.clear_outputs(&real_outputs).expect("clear before selector");
            selector.run(&site).expect("selector run");
            let actual_planes = site.read_planes(&real_outputs).expect("read candidate planes");

            let verdict = candidate.fidelity().judge(
                &expected_planes
                    .iter()
                    .zip(&actual_planes)
                    .map(|(exp, act)| av_gpu_client::tune::diff_plane(exp, act))
                    .collect::<Vec<_>>(),
            );
            assert!(
                matches!(verdict, CompareResult::Pass),
                "selector override {} failed: {verdict:?}",
                candidate.name()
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
