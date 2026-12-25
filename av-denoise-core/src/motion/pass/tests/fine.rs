use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::pass::PassRingBuffers;
use crate::motion::pass::fine::{FineInputs, RecalcScratch, run_fine, run_recalculate, run_subpixel};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::{LevelGuide, coarse_dims, run_downsample};
use crate::motion::pass::params::{COARSE, FINE, LEVEL3, LEVELS, LevelSpec, PassParams};
use crate::motion::pass::ring::{PAIR_STATS_WORDS, RingLayout};
use crate::motion::pass::search::{LevelInputs, LevelOutputs, LevelStarts, run_level_search};
use crate::motion::pass::stats::{
    Level3Inputs,
    QuickInputs,
    StatsScratch,
    run_level3_stats,
    run_quick_noise,
};
use crate::motion::pass::tests::fine_checks::{
    CENTRE_SLOT,
    FineCase,
    FineRun,
    LAG,
    LEVEL3_AREA_WORD,
    LEVEL3_V_WORD,
    RING_DEPTH,
    RING_REACH,
    check_fine_matches_host_reference,
    check_recalculation_fixes_a_small_moving_object,
    check_recalculation_keeps_good_inherited_vectors,
    check_subpixel_offset_recovers_a_fractional_pan,
    slice_words,
};
use crate::motion::pass::tests::fixtures::{fbm_frames, fbm_frames_at};
use crate::motion::pass::tests::reference::{Plane, VectorField, host_recalculate, host_subpixel};
use crate::motion::pass::tests::stats::camera_models;
use crate::motion::tests::gpu_align;
use crate::testing::test_gpu_client;

/// The workgroup size of the grain stats' scope and finish in the twins.
const STATS_THREADS: u32 = 1024;

/// The model of the camera within the uploaded models, after the junk camera.
const CAMERA_INDEX: u32 = 1;

/// The value every ring word starts at, so a read of the wrong slice shows.
const FILLER: f32 = -7.25;

/// A guide built on rust-gpu, on the GPU and read back.
struct BuiltGuide {
    /// The guide on the GPU.
    buffer: GpuBuffer,
    /// The guide read back.
    plane: Plane,
}

/// The guides of one level built on rust-gpu, centre then neighbour.
struct GuidePlanes {
    /// The centre frame's guide.
    centre: BuiltGuide,
    /// The neighbour frame's guide.
    neighbour: BuiltGuide,
}

/// The guide of `level` built from `plane`.
fn rust_gpu_guide(
    client: &GpuClient,
    plane: &GpuBuffer,
    width: u32,
    height: u32,
    level: &LevelSpec,
) -> BuiltGuide {
    let builder = LevelGuide::new(client, level).expect("build the guide");
    let plane_bytes = u64::from(width * height) * WORD_BYTES;
    let scratch = client.alloc(plane_bytes).expect("allocate the guide scratch");
    let guide = client.alloc(plane_bytes).expect("allocate the guide");

    let queued = builder.run(client, plane, width, height, &scratch, &guide);
    queued.expect("the guide queues");
    let samples = client.read(&guide).expect("read the guide");
    let read_back = Plane::new(width, height, samples);

    BuiltGuide {
        buffer: guide,
        plane: read_back,
    }
}

/// The ring buffers one rust-gpu fine run writes, with their layout.
struct GpuRing {
    /// Each fine block's whole-pixel vector, two `i32` words per block.
    vectors: GpuBuffer,
    /// Each fine block's sub-pixel offset, laid out as the vectors.
    offsets: GpuBuffer,
    /// Each fine block's match cost.
    costs: GpuBuffer,
    /// The pair stats of each centre slot and lag.
    stats: GpuBuffer,
    /// Where each centre slot and lag sits in the buffers.
    layout: RingLayout,
}

impl GpuRing {
    /// A ring laid out by `layout` that holds the words `vectors` and `stats`, with [FILLER] in
    /// its offsets and costs.
    fn filled(client: &GpuClient, layout: RingLayout, vectors: &[i32], stats: &[f32]) -> Self {
        let offset_words = vec![FILLER; vectors.len()];
        let cost_words = layout.cost_bytes() / WORD_BYTES;
        let costs = vec![FILLER; cost_words as usize];

        Self {
            vectors: client.upload(vectors).expect("upload the ring vectors"),
            offsets: client.upload(&offset_words).expect("upload the ring offsets"),
            costs: client.upload(&costs).expect("upload the ring costs"),
            stats: client.upload(stats).expect("upload the ring stats"),
            layout,
        }
    }

    /// An empty ring over the fine grid of a `width` by `height` frame.
    fn empty(client: &GpuClient, width: u32, height: u32) -> Self {
        let layout = ring_layout(client, width, height);
        let vector_words = layout.vector_bytes() / WORD_BYTES;
        let stats_words = layout.stats_bytes() / WORD_BYTES;
        let vectors = vec![0_i32; vector_words as usize];
        let stats = vec![FILLER; stats_words as usize];

        Self::filled(client, layout, &vectors, &stats)
    }

    fn buffers(&self) -> PassRingBuffers<'_> {
        PassRingBuffers {
            vectors: &self.vectors,
            offsets: &self.offsets,
            confidence: &self.costs,
            stats: &self.stats,
            layout: &self.layout,
        }
    }

    /// The stats words of [CENTRE_SLOT] and [LAG].
    fn stats_range(&self) -> BufferRange<'_> {
        let offset = self.layout.stats_offset(CENTRE_SLOT, LAG) as u64;
        let bytes = PAIR_STATS_WORDS * WORD_BYTES;

        self.stats.range(offset, bytes)
    }

    /// The vectors, costs and offsets of [CENTRE_SLOT] and [LAG], over `blocks` fine blocks.
    fn read_slice(&self, client: &GpuClient, blocks: usize) -> FineOutputs {
        let vector_words: Vec<u32> = client.read(&self.vectors).expect("read the vectors");
        let cost_words: Vec<f32> = client.read(&self.costs).expect("read the costs");
        let offset_words: Vec<f32> = client.read(&self.offsets).expect("read the offsets");
        let vector_offset = self.layout.vector_offset(CENTRE_SLOT, LAG);
        let cost_offset = self.layout.cost_offset(CENTRE_SLOT, LAG);

        FineOutputs {
            vectors: slice_words(&vector_words, vector_offset, blocks * 2),
            costs: slice_words(&cost_words, cost_offset, blocks),
            offsets: slice_words(&offset_words, vector_offset, blocks * 2),
        }
    }
}

/// One fine kernel's slice of the ring after it ran.
struct FineOutputs {
    /// Two words per block, the vector's bits.
    vectors: Vec<u32>,
    /// Each block's match cost.
    costs: Vec<f32>,
    /// Two words per block, the sub-pixel offset.
    offsets: Vec<f32>,
}

/// The ring layout of a `width` by `height` frame on `client`.
fn ring_layout(client: &GpuClient, width: u32, height: u32) -> RingLayout {
    let fine_grid = PassGrid::for_level(width, height, &FINE);
    let align = gpu_align(client);

    RingLayout::new(&fine_grid, RING_REACH, RING_DEPTH, align)
}

/// Searches the coarse level and levels 1 to 3 on rust-gpu, each seeded by the one before, and
/// returns the level-3 vectors.
fn search_levels(
    client: &GpuClient,
    guides: &[GuidePlanes],
    camera: &GpuBuffer,
    stats: BufferRange<'_>,
    size: (u32, u32),
) -> GpuBuffer {
    let (width, height) = size;
    let (coarse_width, coarse_height) = coarse_dims(width, height);
    let coarse_bytes = u64::from(coarse_width * coarse_height) * WORD_BYTES;
    let first = &guides[0];
    let coarse_centre = client.alloc(coarse_bytes).expect("allocate the coarse guide");
    let coarse_neighbour = client.alloc(coarse_bytes).expect("allocate the coarse guide");
    let centre_queued = run_downsample(client, &first.centre.buffer, width, height, &coarse_centre);
    centre_queued.expect("the downsample queues");
    let neighbour_queued = run_downsample(client, &first.neighbour.buffer, width, height, &coarse_neighbour);
    neighbour_queued.expect("the downsample queues");

    let coarse_search = LevelSearch {
        centre: &coarse_centre,
        neighbour: &coarse_neighbour,
        camera,
        stats,
        size: (coarse_width, coarse_height),
    };
    let mut parent = coarse_search.run(client, &COARSE, LevelStarts::Coarse);

    for (index, (level, level_guides)) in LEVELS.iter().zip(guides).enumerate() {
        let starts = if index == 0 {
            LevelStarts::Camera {
                seeds: None,
                coarse: Some(&parent),
            }
        } else {
            LevelStarts::Parent(&parent)
        };
        let search = LevelSearch {
            centre: &level_guides.centre.buffer,
            neighbour: &level_guides.neighbour.buffer,
            camera,
            stats,
            size,
        };
        parent = search.run(client, level, starts);
    }

    parent
}

/// What one level search of the twins reads besides its starts.
struct LevelSearch<'a> {
    /// The centre frame's guide.
    centre: &'a GpuBuffer,
    /// The neighbour frame's guide.
    neighbour: &'a GpuBuffer,
    /// The junk camera then the case's camera.
    camera: &'a GpuBuffer,
    /// The pair stats words.
    stats: BufferRange<'a>,
    /// The guide's width and height.
    size: (u32, u32),
}

impl LevelSearch<'_> {
    /// Searches `level` from `starts` and returns its vectors.
    fn run(&self, client: &GpuClient, level: &LevelSpec, starts: LevelStarts) -> GpuBuffer {
        let (width, height) = self.size;
        let grid = PassGrid::for_level(width, height, level);
        let blocks = grid.blocks();
        let vectors = client
            .alloc(blocks * 2 * WORD_BYTES)
            .expect("allocate the vectors");
        let costs = client.alloc(blocks * WORD_BYTES).expect("allocate the costs");

        let inputs = LevelInputs {
            centre: self.centre,
            neighbour: self.neighbour,
            starts,
            camera: self.camera,
            camera_index: CAMERA_INDEX,
            guide_stats: self.stats,
            width,
            height,
            params: PassParams::default(),
        };
        let outputs = LevelOutputs {
            vectors: vectors.whole(),
            costs: costs.whole(),
        };
        let queued = run_level_search(client, level, &inputs, &outputs);
        queued.expect("the level search queues");

        vectors
    }
}

/// Runs the pass up to the fine level on rust-gpu, writing one ring slice.
///
/// Without a parent the coarse level and levels 1 to 3 search the pair, seeded by the camera.
fn fine_on_rust_gpu(case: &FineCase) -> FineRun {
    let client = test_gpu_client();
    let width = case.centre.width;
    let height = case.centre.height;
    let params = PassParams::default();
    let fine_grid = PassGrid::for_level(width, height, &FINE);
    let level3_grid = PassGrid::for_level(width, height, &LEVEL3);
    let ring = GpuRing::empty(&client, width, height);
    let stats = ring.stats_range();

    let centre_plane = client
        .upload_read_only(&case.centre.samples)
        .expect("upload the centre");
    let neighbour_plane = client
        .upload_read_only(&case.neighbour.samples)
        .expect("upload the neighbour");
    let models = camera_models(case.camera);
    let camera = client.upload_read_only(&models).expect("upload the camera");

    let mut guides = Vec::with_capacity(LEVELS.len());
    for level in &LEVELS {
        let centre = rust_gpu_guide(&client, &centre_plane, width, height, level);
        let neighbour = rust_gpu_guide(&client, &neighbour_plane, width, height, level);
        guides.push(GuidePlanes { centre, neighbour });
    }

    let fine_guides = guides.last().expect("three levels built guides");
    let scratch = StatsScratch::new(&client, width, height, STATS_THREADS).expect("allocate the scratch");
    let quick = QuickInputs {
        centre: &fine_guides.centre.buffer,
        neighbour: &fine_guides.neighbour.buffer,
        camera: &camera,
        camera_index: CAMERA_INDEX,
        width,
        height,
        quantile: params.guide_quantile,
    };
    let quick_queued = run_quick_noise(&client, &quick, &scratch, stats);
    quick_queued.expect("the quick noise queues");

    let parent = match case.parent {
        Some(field) => {
            let words: Vec<i32> = field.vectors.iter().flatten().copied().collect();
            client.upload_read_only(&words).expect("upload the parent")
        },
        None => search_levels(&client, &guides, &camera, stats, (width, height)),
    };

    let level3 = Level3Inputs {
        vectors: &parent,
        centre: &fine_guides.centre.buffer,
        neighbour: &fine_guides.neighbour.buffer,
        width,
        height,
    };
    let level3_queued = run_level3_stats(&client, &level3, &scratch, stats);
    level3_queued.expect("the level-3 stats queue");

    let inputs = FineInputs {
        parent: &parent,
        centre: &fine_guides.centre.buffer,
        neighbour: &fine_guides.neighbour.buffer,
        width,
        height,
        params,
    };
    let recalc_scratch = RecalcScratch::new(&client, width, height).expect("allocate the recalc scratch");
    let ring_buffers = ring.buffers();
    let fine_queued = run_fine(&client, &inputs, &recalc_scratch, &ring_buffers, CENTRE_SLOT, LAG);
    fine_queued.expect("the fine level queues");

    let blocks = fine_grid.blocks() as usize;
    let outputs = ring.read_slice(&client, blocks);
    let parent_words: Vec<i32> = client.read(&parent).expect("read the parent");
    let parent_field = VectorField::from_words(level3_grid.blocks_x, level3_grid.blocks_y, &parent_words);
    let stats_words: Vec<f32> = client.read(&ring.stats).expect("read the stats");
    let stats_offset = ring.layout.stats_offset(CENTRE_SLOT, LAG);
    let pair_stats = slice_words(&stats_words, stats_offset, PAIR_STATS_WORDS as usize);
    let field_words: Vec<i32> = outputs.vectors.iter().map(|word| *word as i32).collect();
    let field = VectorField::from_words(fine_grid.blocks_x, fine_grid.blocks_y, &field_words);
    let (pairs, _) = outputs.offsets.as_chunks::<2>();
    let offsets = pairs.to_vec();
    let fine_planes = guides.pop().expect("three levels built guides");

    FineRun {
        centre: fine_planes.centre.plane,
        neighbour: fine_planes.neighbour.plane,
        parent: parent_field,
        v: pair_stats[LEVEL3_V_WORD],
        area: pair_stats[LEVEL3_AREA_WORD],
        field,
        costs: outputs.costs,
        offsets,
    }
}

#[test]
fn recalculation_keeps_good_inherited_vectors_on_rust_gpu() {
    check_recalculation_keeps_good_inherited_vectors(fine_on_rust_gpu);
}

#[test]
fn recalculation_fixes_a_small_moving_object_on_rust_gpu() {
    check_recalculation_fixes_a_small_moving_object(fine_on_rust_gpu);
}

#[test]
fn subpixel_offset_recovers_a_fractional_pan_on_rust_gpu() {
    check_subpixel_offset_recovers_a_fractional_pan(fine_on_rust_gpu);
}

#[test]
fn fine_matches_host_reference_on_rust_gpu() {
    check_fine_matches_host_reference(fine_on_rust_gpu);
}

#[test]
fn a_recalculation_radius_without_an_entry_is_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (96, 64);
    let ring = GpuRing::empty(&gpu, width, height);
    let guide_bytes = u64::from(width * height) * WORD_BYTES;
    let guide = gpu.alloc(guide_bytes).expect("allocate the guide");
    let params = PassParams {
        recalc_radius: 3,
        ..PassParams::default()
    };
    let inputs = FineInputs {
        parent: &guide,
        centre: &guide,
        neighbour: &guide,
        width,
        height,
        params,
    };
    let recalc_scratch = RecalcScratch::new(&gpu, width, height).expect("allocate the recalc scratch");
    let ring_buffers = ring.buffers();

    let queued = run_recalculate(&gpu, &inputs, &recalc_scratch, &ring_buffers, CENTRE_SLOT, LAG);

    assert!(
        matches!(queued, Err(GpuError::MissingVariant { .. })),
        "production recalculates 2 px either side, got {queued:?}"
    );
}

#[test]
fn a_lag_past_the_ring_is_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (96, 64);
    let ring = GpuRing::empty(&gpu, width, height);
    let guide_bytes = u64::from(width * height) * WORD_BYTES;
    let guide = gpu.alloc(guide_bytes).expect("allocate the guide");
    let inputs = FineInputs {
        parent: &guide,
        centre: &guide,
        neighbour: &guide,
        width,
        height,
        params: PassParams::default(),
    };
    let ring_buffers = ring.buffers();
    let past = 2 * RING_REACH as i32 + 1;

    let queued = run_subpixel(&gpu, &inputs, &ring_buffers, CENTRE_SLOT, past);

    assert!(
        matches!(queued, Err(GpuError::LaunchMismatch { .. })),
        "lag {past} lies past a ring reaching {RING_REACH} frames, got {queued:?}"
    );
}

#[test]
fn recalculation_handles_zero_failing_blocks_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (128, 96);
    let params = PassParams::default();
    let fine_grid = PassGrid::for_level(width, height, &FINE);
    let level3_grid = PassGrid::for_level(width, height, &LEVEL3);
    let plate = fbm_frames(width, height, &[(0, 0)]).remove(0);
    let guide = gpu.upload_read_only(&plate.samples).expect("upload the guide");

    let parent_blocks = level3_grid.blocks() as usize;
    let parent_words = vec![0_i32; parent_blocks * 2];
    let parent = gpu.upload_read_only(&parent_words).expect("upload the parent");
    let parent_field = VectorField::from_words(level3_grid.blocks_x, level3_grid.blocks_y, &parent_words);

    let layout = ring_layout(&gpu, width, height);
    let vector_words = (layout.vector_bytes() / WORD_BYTES) as usize;
    let stats_words = (layout.stats_bytes() / WORD_BYTES) as usize;
    let vectors = vec![-99_i32; vector_words];
    let mut stats = vec![FILLER; stats_words];
    let stats_start = layout.stats_offset(CENTRE_SLOT, LAG) / size_of::<f32>();
    let v = 1.0e-4_f32;
    let area = 1.0_f32;
    stats[stats_start + LEVEL3_V_WORD] = v;
    stats[stats_start + LEVEL3_AREA_WORD] = area;
    let ring = GpuRing::filled(&gpu, layout, &vectors, &stats);

    let inputs = FineInputs {
        parent: &parent,
        centre: &guide,
        neighbour: &guide,
        width,
        height,
        params,
    };
    let recalc_scratch = RecalcScratch::new(&gpu, width, height).expect("allocate the recalc scratch");
    let ring_buffers = ring.buffers();
    let queued = run_recalculate(&gpu, &inputs, &recalc_scratch, &ring_buffers, CENTRE_SLOT, LAG);
    queued.expect("the recalculation queues");

    let indirect: Vec<u32> = gpu
        .read(&recalc_scratch.indirect)
        .expect("read the indirect args");
    assert_eq!(indirect, [0, 1, 1, 0], "zero blocks should fail the gate");

    let blocks = fine_grid.blocks() as usize;
    let outputs = ring.read_slice(&gpu, blocks);
    let field_words: Vec<i32> = outputs.vectors.iter().map(|word| *word as i32).collect();
    let field = VectorField::from_words(fine_grid.blocks_x, fine_grid.blocks_y, &field_words);
    let host = host_recalculate(&plate, &plate, &parent_field, v, area, &params);

    assert_eq!(field, host.field);
    assert!(host.searched.iter().all(|searched| !searched));
    for (index, (gpu_cost, host_cost)) in outputs.costs.iter().zip(&host.costs).enumerate() {
        assert!(
            (gpu_cost - host_cost).abs() <= 1e-6,
            "block {index}: gpu cost {gpu_cost} host {host_cost}"
        );
    }
}

#[test]
fn subpixel_round_zero_tile_and_global_fallback_match_host_reference_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (128, 96);
    let fine_grid = PassGrid::for_level(width, height, &FINE);
    let blocks = fine_grid.blocks() as usize;
    let shifts = [(0.0, 0.0), (2.35, -1.25)];
    let mut plates = fbm_frames_at(width, height, &shifts);
    let neighbour_plate = plates.pop().expect("two plates");
    let centre_plate = plates.pop().expect("two plates");
    let centre = gpu
        .upload_read_only(&centre_plate.samples)
        .expect("upload the centre");
    let neighbour = gpu
        .upload_read_only(&neighbour_plate.samples)
        .expect("upload the neighbour");

    let mut field_vectors = Vec::with_capacity(blocks);
    for _block_y in 0..fine_grid.blocks_y {
        for block_x in 0..fine_grid.blocks_x {
            let vector = if block_x < fine_grid.blocks_x / 2 {
                [2, -1]
            } else {
                [-1, 2]
            };
            field_vectors.push(vector);
        }
    }

    let field = VectorField {
        blocks_x: fine_grid.blocks_x,
        blocks_y: fine_grid.blocks_y,
        vectors: field_vectors,
    };
    let layout = ring_layout(&gpu, width, height);
    let vector_words = (layout.vector_bytes() / WORD_BYTES) as usize;
    let stats_words = (layout.stats_bytes() / WORD_BYTES) as usize;
    let vector_start = layout.vector_offset(CENTRE_SLOT, LAG) / size_of::<i32>();
    let stats_start = layout.stats_offset(CENTRE_SLOT, LAG) / size_of::<f32>();
    let v = 1.0e-4_f32;
    let mut vectors = vec![0_i32; vector_words];
    for (index, vector) in field.vectors.iter().enumerate() {
        vectors[vector_start + index * 2] = vector[0];
        vectors[vector_start + index * 2 + 1] = vector[1];
    }

    let mut stats = vec![FILLER; stats_words];
    stats[stats_start + LEVEL3_V_WORD] = v;

    let cases = [(1_u32, 1.5_f32), (3_u32, 1.5_f32), (3_u32, 2.5_f32)];
    for (lk_rounds, lk_clip) in cases {
        let params = PassParams {
            lk_rounds,
            lk_clip,
            ..PassParams::default()
        };
        let case_layout = layout.clone();
        let ring = GpuRing::filled(&gpu, case_layout, &vectors, &stats);
        let inputs = FineInputs {
            parent: &centre,
            centre: &centre,
            neighbour: &neighbour,
            width,
            height,
            params,
        };
        let ring_buffers = ring.buffers();
        let queued = run_subpixel(&gpu, &inputs, &ring_buffers, CENTRE_SLOT, LAG);
        queued.expect("the subpixel pass queues");

        let outputs = ring.read_slice(&gpu, blocks);
        let (gpu_offsets, _) = outputs.offsets.as_chunks::<2>();
        let host_offsets = host_subpixel(&centre_plate, &neighbour_plate, &field, v, &params);
        for (index, (gpu_offset, host_offset)) in gpu_offsets.iter().zip(&host_offsets).enumerate() {
            let gap_x = (gpu_offset[0] - host_offset[0]).abs();
            let gap_y = (gpu_offset[1] - host_offset[1]).abs();
            assert!(
                gap_x <= 1e-4 && gap_y <= 1e-4,
                "rounds={lk_rounds} clip={lk_clip} block {index}: gpu {gpu_offset:?} host {host_offset:?}"
            );
        }
    }
}
