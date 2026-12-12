use crate::tune::SiteCandidate;
use crate::tune::sites::RecalculateCandidate;

#[test]
fn recalculate_candidate_names_round_trip() {
    for &candidate in RecalculateCandidate::ALL {
        let name = candidate.name();
        let parsed = RecalculateCandidate::from_name(name);
        assert_eq!(parsed, Some(candidate), "{name}");
    }

    assert_eq!(RecalculateCandidate::baseline(), RecalculateCandidate::Baseline);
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

    use crate::gpu::{BufferRange, GpuBuffer, GpuClient, WORD_BYTES};
    use crate::motion::pass::PassRingBuffers;
    use crate::motion::pass::fine::{FineInputs, RecalcScratch, reset_recalculate, run_recalculate_gate};
    use crate::motion::pass::grid::PassGrid;
    use crate::motion::pass::params::{FINE, LEVEL3, PassParams};
    use crate::motion::pass::ring::{PAIR_STATS_WORDS, RingLayout};
    use crate::motion::pass::tests::fixtures::fbm_frames_at;
    use crate::motion::tests::gpu_align;
    use crate::testing::test_gpu_client;
    use crate::tune::sites::{MOTION_RECALCULATE, MotionRecalculateSite, RecalculateCandidate};

    const CENTRE_SLOT: u32 = 0;
    const LAG: i32 = 1;
    const LEVEL3_V_WORD: usize = 2;
    const LEVEL3_AREA_WORD: usize = 3;

    struct RecalcFixture {
        centre: GpuBuffer,
        neighbour: GpuBuffer,
        parent: GpuBuffer,
        vectors: GpuBuffer,
        offsets: GpuBuffer,
        costs: GpuBuffer,
        stats: GpuBuffer,
        scratch: RecalcScratch,
        layout: RingLayout,
        width: u32,
        height: u32,
        blocks: usize,
    }

    impl RecalcFixture {
        fn new(
            client: &GpuClient,
            width: u32,
            height: u32,
            shift: (f64, f64),
            distinct_parents: bool,
            flat_guides: bool,
            perturb_parent: bool,
        ) -> Self {
            let (centre_host, neighbour_host) = if flat_guides {
                let len = (width * height) as usize;
                let mut neighbour = vec![0.5_f32; len];
                if perturb_parent {
                    // Add a subtle ramp on one corner so gate can still fail when requested.
                    for y in 0..height {
                        for x in 0..width {
                            let idx = (y * width + x) as usize;
                            neighbour[idx] = 0.5 + 0.02 * ((x + y) % 2) as f32;
                        }
                    }
                }
                (vec![0.5_f32; len], neighbour)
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

            let grid = PassGrid::for_level(width, height, &FINE);
            let parent_grid = PassGrid::for_level(width, height, &LEVEL3);
            let parent_count = parent_grid.blocks() as usize;
            let mut parent_host = vec![0_i32; parent_count * 2];
            let base_dx = shift.0.round() as i32;
            let base_dy = shift.1.round() as i32;

            for parent_y in 0..parent_grid.blocks_y {
                for parent_x in 0..parent_grid.blocks_x {
                    let index = (parent_y * parent_grid.blocks_x + parent_x) as usize;
                    let offset = index * 2;
                    let wrong_half = perturb_parent && ((parent_x + parent_y) % 2 == 0);
                    if distinct_parents {
                        let jitter_x = if wrong_half { 2 } else { 0 };
                        let jitter_y = if wrong_half { -2 } else { 0 };
                        parent_host[offset] = base_dx + jitter_x + ((parent_x % 3) as i32 - 1);
                        parent_host[offset + 1] = base_dy + jitter_y + ((parent_y % 3) as i32 - 1);
                    } else if wrong_half {
                        parent_host[offset] = base_dx + 2;
                        parent_host[offset + 1] = base_dy - 1;
                    } else {
                        parent_host[offset] = base_dx;
                        parent_host[offset + 1] = base_dy;
                    }
                }
            }

            let align = gpu_align(client);
            let layout = RingLayout::new(&grid, 1, 1, align);

            let stats_words = (layout.stats_bytes() / WORD_BYTES) as usize;
            let mut stats_host = vec![0.0_f32; stats_words];
            let stats_start = layout.stats_offset(CENTRE_SLOT, LAG) / size_of::<f32>();
            stats_host[stats_start + LEVEL3_V_WORD] = 1.0e-5;
            stats_host[stats_start + LEVEL3_AREA_WORD] = 0.5;

            let parent = client.upload_read_only(&parent_host).expect("upload parent");
            let vectors = client.alloc(layout.vector_bytes()).expect("allocate vectors");
            let offsets = client.alloc(layout.vector_bytes()).expect("allocate offsets");
            let costs = client.alloc(layout.cost_bytes()).expect("allocate costs");
            let stats = client.upload_read_only(&stats_host).expect("upload stats");
            let scratch = RecalcScratch::new(client, width, height).expect("allocate recalc scratch");

            Self {
                centre,
                neighbour,
                parent,
                vectors,
                offsets,
                costs,
                stats,
                scratch,
                layout,
                width,
                height,
                blocks: grid.blocks() as usize,
            }
        }

        fn ring_buffers(&self) -> PassRingBuffers<'_> {
            PassRingBuffers {
                vectors: &self.vectors,
                offsets: &self.offsets,
                costs: &self.costs,
                stats: &self.stats,
                layout: &self.layout,
            }
        }

        fn stats_range(&self) -> BufferRange<'_> {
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

        fn run_gate(&self, client: &GpuClient, params: PassParams) -> u32 {
            let ring = self.ring_buffers();
            let inputs = self.fine_inputs(params);
            let stats = self.stats_range();

            reset_recalculate(client, &self.scratch).expect("reset indirect");
            run_recalculate_gate(client, &inputs, &self.scratch, &ring, stats, CENTRE_SLOT, LAG)
                .expect("run recalculate gate");

            let pending = client
                .read_async_batch(&[self.scratch.indirect.whole()])
                .expect("read indirect");
            let indirect = pending
                .finish_with(|slices| bytemuck::pod_collect_to_vec::<u8, u32>(slices[0]))
                .expect("finish indirect read");

            indirect[0]
        }

        fn read_worklist(&self, client: &GpuClient, count: u32) -> Vec<u32> {
            if count == 0 {
                return Vec::new();
            }

            let range = self.scratch.worklist.range(0, u64::from(count) * WORD_BYTES);
            let pending = client.read_async_batch(&[range]).expect("read worklist");
            pending
                .finish_with(|slices| bytemuck::pod_collect_to_vec::<u8, u32>(slices[0]))
                .expect("finish worklist read")
        }

        fn read_ring_slice(&self, client: &GpuClient) -> (Vec<i32>, Vec<f32>) {
            let vector_offset = self.layout.vector_offset(CENTRE_SLOT, LAG) as u64;
            let cost_offset = self.layout.cost_offset(CENTRE_SLOT, LAG) as u64;
            let vector_bytes = (self.blocks * 2) as u64 * WORD_BYTES;
            let cost_bytes = self.blocks as u64 * WORD_BYTES;
            let ranges = [
                self.vectors.range(vector_offset, vector_bytes),
                self.costs.range(cost_offset, cost_bytes),
            ];
            let pending = client.read_async_batch(&ranges).expect("read ring slice");
            pending
                .finish_with(|slices| {
                    let vectors = bytemuck::pod_collect_to_vec::<u8, i32>(slices[0]);
                    let costs = bytemuck::pod_collect_to_vec::<u8, f32>(slices[1]);
                    (vectors, costs)
                })
                .expect("finish ring read")
        }
    }

    fn verify_all_candidates(
        client: &GpuClient,
        fixture: &RecalcFixture,
        params: PassParams,
        expect_failing: bool,
        label: &str,
    ) {
        let failing_count = fixture.run_gate(client, params);
        if expect_failing {
            assert!(
                failing_count > 0,
                "expected non-zero failing worklist ({label}), got 0"
            );
        } else {
            assert_eq!(failing_count, 0, "expected empty failing worklist ({label})");
        }

        let ring = fixture.ring_buffers();
        let inputs = fixture.fine_inputs(params);
        let stats = fixture.stats_range();
        let site =
            MotionRecalculateSite::new(client, &inputs, &fixture.scratch, &ring, stats, CENTRE_SLOT, LAG)
                .expect("construct motion_recalculate site");

        let limits = DeviceLimits::from_gpu_client(client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

        let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
        site.launch(RecalculateCandidate::Baseline, &baseline_outputs)
            .expect("launch baseline");

        let candidate_outputs = site.scratch_outputs().expect("candidate scratch");

        for &candidate in &allowed {
            if candidate == RecalculateCandidate::Baseline {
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
                "candidate {} failed parity ({label}, failing={failing_count}): {verdict:?}",
                candidate.name(),
            );
        }
    }

    #[test]
    fn recalculate_warp32_legality_respects_plane_size() {
        let client = test_gpu_client();
        let fixture = RecalcFixture::new(&client, 64, 64, (1.0, -1.0), false, false, true);
        let ring = fixture.ring_buffers();
        let inputs = fixture.fine_inputs(PassParams::default());
        let stats = fixture.stats_range();
        let site =
            MotionRecalculateSite::new(&client, &inputs, &fixture.scratch, &ring, stats, CENTRE_SLOT, LAG)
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
        assert_eq!(allowed_w32.len(), RecalculateCandidate::ALL.len());

        let allowed_intel = legal_candidates(&site, &intel_sub32, &legality).expect("intel");
        assert_eq!(allowed_intel, vec![RecalculateCandidate::Baseline]);

        let allowed_w64 = legal_candidates(&site, &wave64_only, &legality).expect("wave64");
        assert_eq!(allowed_w64, vec![RecalculateCandidate::Baseline]);
    }

    #[test]
    fn recalculate_candidates_match_baseline_across_sizes_starts_and_zero_failing() {
        let client = test_gpu_client();
        let params = PassParams::default();

        // Non-multiple dimensions with distinct parent starts (exercises both distinct == 1 and 2).
        let distinct_non_multiple = RecalcFixture::new(&client, 137, 83, (2.0, -3.0), true, false, true);
        verify_all_candidates(&client, &distinct_non_multiple, params, true, "137x83 distinct");

        // Uniform parent starts (exercises distinct == 1).
        let uniform_non_multiple = RecalcFixture::new(&client, 137, 83, (1.0, -2.0), false, false, true);
        verify_all_candidates(&client, &uniform_non_multiple, params, true, "137x83 uniform");

        // Aligned dimensions with distinct parent starts.
        let aligned_distinct = RecalcFixture::new(&client, 256, 144, (-2.0, 1.0), true, false, true);
        verify_all_candidates(&client, &aligned_distinct, params, true, "256x144 distinct");

        // Flat tie-break with failing blocks.
        let flat_tie = RecalcFixture::new(&client, 137, 83, (1.0, -1.0), true, true, true);
        verify_all_candidates(&client, &flat_tie, params, true, "137x83 flat tie");

        // Zero failing blocks (identical flat frames, zero shift, unperturbed parents).
        let zero_failing = RecalcFixture::new(&client, 137, 83, (0.0, 0.0), false, true, false);
        verify_all_candidates(&client, &zero_failing, params, false, "137x83 zero failing");
    }

    #[test]
    fn recalculate_preserves_passing_ring_blocks_and_runs_selector_and_tune_site() {
        let client = test_gpu_client();
        let params = PassParams::default();
        let fixture = RecalcFixture::new(&client, 137, 83, (2.0, -1.0), true, false, true);

        let failing_count = fixture.run_gate(&client, params);
        assert!(failing_count > 0, "need failing blocks");
        assert!(
            (failing_count as usize) < fixture.blocks,
            "need both passing and failing blocks to verify ring preservation"
        );

        let worklist = fixture.read_worklist(&client, failing_count);
        let mut is_failing = vec![false; fixture.blocks];
        for block_index in worklist {
            is_failing[block_index as usize] = true;
        }

        let (gate_vecs, gate_costs) = fixture.read_ring_slice(&client);

        let ring = fixture.ring_buffers();
        let inputs = fixture.fine_inputs(params);
        let stats = fixture.stats_range();
        let site =
            MotionRecalculateSite::new(&client, &inputs, &fixture.scratch, &ring, stats, CENTRE_SLOT, LAG)
                .expect("construct site");

        let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
        site.launch(RecalculateCandidate::Baseline, &baseline_outputs)
            .expect("launch baseline");

        let limits = DeviceLimits::from_gpu_client(&client);
        let legality = Legality::default();
        let allowed = legal_candidates(&site, &limits, &legality).expect("legal candidates");

        for &candidate in &allowed {
            // Re-run gate so passing blocks are freshly written in the ring.
            let rerun_failing = fixture.run_gate(&client, params);
            assert_eq!(rerun_failing, failing_count);

            let plan = KernelPlan::baseline().with_site(MOTION_RECALCULATE, candidate.name());
            let kernels = EngineKernels {
                plan,
                ..EngineKernels::default()
            };
            let selector = KernelSelector::new(&client, kernels);

            selector.run(&site).expect("selector run");

            // Passing blocks in the ring must be bit-identical to what gate wrote.
            let (after_vecs, after_costs) = fixture.read_ring_slice(&client);
            for block_index in 0..fixture.blocks {
                if !is_failing[block_index] {
                    assert_eq!(
                        after_vecs[block_index * 2],
                        gate_vecs[block_index * 2],
                        "passing block {block_index} dx overwritten by {}",
                        candidate.name()
                    );
                    assert_eq!(
                        after_vecs[block_index * 2 + 1],
                        gate_vecs[block_index * 2 + 1],
                        "passing block {block_index} dy overwritten by {}",
                        candidate.name()
                    );
                    assert_eq!(
                        after_costs[block_index].to_bits(),
                        gate_costs[block_index].to_bits(),
                        "passing block {block_index} cost overwritten by {}",
                        candidate.name()
                    );
                }
            }
        }

        // Verify tune_site smoke leaves passing blocks in the ring untouched.
        let rerun_failing = fixture.run_gate(&client, params);
        assert_eq!(rerun_failing, failing_count);

        let decide = DecideLimits {
            min_samples: 2,
            ..DecideLimits::default()
        };
        let ranking = tune_site(&site, PriorityTable::neutral(), SearchMode::Exhaustive, &decide)
            .expect("tune_site smoke");
        assert_eq!(ranking.candidates.len(), allowed.len());

        let (post_tune_vecs, post_tune_costs) = fixture.read_ring_slice(&client);
        for block_index in 0..fixture.blocks {
            if !is_failing[block_index] {
                assert_eq!(post_tune_vecs[block_index * 2], gate_vecs[block_index * 2]);
                assert_eq!(
                    post_tune_vecs[block_index * 2 + 1],
                    gate_vecs[block_index * 2 + 1]
                );
                assert_eq!(
                    post_tune_costs[block_index].to_bits(),
                    gate_costs[block_index].to_bits()
                );
            }
        }
    }
}
