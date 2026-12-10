use std::fmt;

use cubecl::prelude::*;

use crate::gpu::parity::{assert_sum_parity, cubecl_client, is_bit_exact, read_cubecl, read_cubecl_u32};
use crate::gpu::{GpuApi, GpuBuffer, GpuClient, GpuError, WORD_BYTES, shader_index};
use crate::motion::gpu::pass::guide::{GpuLevelGuide, run_downsample};
use crate::motion::gpu::pass::search::{
    GpuLevelInputs,
    GpuLevelOutputs,
    GpuLevelStarts,
    SEARCH_VARIANTS,
    SearchStarts,
    run_level_search,
    search_variant,
};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::coarse_dims;
use crate::motion::pass::params::{COARSE, COARSE_STEP, LEVELS, LevelSpec, PassParams};
use crate::motion::pass::search::{
    LevelInputs,
    LevelOutputs,
    LevelStarts,
    run_level_search as cubecl_level_search,
};
use crate::motion::pass::tests::fixtures::{GRAIN_SIGMA, add, fbm_frames, grain, grain_stats};
use crate::motion::pass::tests::levels::{
    JUNK_CAMERA,
    LevelRun,
    LevelsCase,
    OFF_THE_COARSE_GRID,
    ON_THE_COARSE_GRID,
    TINY_ODD_FRAME,
    ZOOM_PAN_CAMERA,
    check_clumped_flat_does_not_lock_to_grain,
    check_levels_match_host,
    check_levels_on_a_tiny_odd_frame,
    check_whole_coarse_pixel_pan_is_found_by_the_coarse_level,
    check_whole_pixel_pan_is_found_at_every_level,
    stats_words,
};
use crate::motion::pass::tests::reference::{Plane, VectorField, host_downsample};
use crate::motion::tests::gpu::{MOTION_PARITY_SIZES, assert_vectors_parity, hashed_values};
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::upload;

/// The model every search reads, after [JUNK_CAMERA].
const CAMERA_INDEX: u32 = 1;

/// The whole-pixel pan between the parity frames.
const PARITY_PAN: (i32, i32) = (3, -2);

/// The camera models and pair stats every level of one run reads.
struct SharedInputs {
    /// [JUNK_CAMERA] then the case's camera.
    camera: GpuBuffer,
    /// The pair stats words.
    stats: GpuBuffer,
}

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
    let builder = GpuLevelGuide::new(client, level).expect("build the guide");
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

/// The level-1 guide averaged down to the coarse guide.
fn rust_gpu_coarse_guide(client: &GpuClient, first_guide: &GpuBuffer, width: u32, height: u32) -> BuiltGuide {
    let (coarse_width, coarse_height) = coarse_dims(width, height);
    let coarse_bytes = u64::from(coarse_width * coarse_height) * WORD_BYTES;
    let coarse = client.alloc(coarse_bytes).expect("allocate the coarse guide");

    let queued = run_downsample(client, first_guide, width, height, &coarse);
    queued.expect("the downsample queues");
    let samples = client.read(&coarse).expect("read the coarse guide");
    let read_back = Plane::new(coarse_width, coarse_height, samples);

    BuiltGuide {
        buffer: coarse,
        plane: read_back,
    }
}

/// One level's vectors on the GPU, with its field and costs read back.
struct SearchResult {
    /// Two `i32` words per block.
    vectors: GpuBuffer,
    /// The vectors read back.
    field: VectorField,
    /// Each block's winning SSD.
    costs: Vec<f32>,
}

/// The guides of one level, centre then neighbour.
struct LevelGuides<'a> {
    /// The centre frame's guide.
    centre: &'a GpuBuffer,
    /// The neighbour frame's guide.
    neighbour: &'a GpuBuffer,
}

/// Runs one level search on rust-gpu and reads back its field and costs.
fn search_one_level(
    client: &GpuClient,
    level: &LevelSpec,
    guides: LevelGuides,
    starts: GpuLevelStarts,
    shared: &SharedInputs,
    size: (u32, u32),
) -> SearchResult {
    let (width, height) = size;
    let grid = PassGrid::for_level(width, height, level);
    let blocks = grid.blocks();
    let vectors = client
        .alloc(blocks * 2 * WORD_BYTES)
        .expect("allocate the vectors");
    let costs = client.alloc(blocks * WORD_BYTES).expect("allocate the costs");

    let inputs = GpuLevelInputs {
        centre: guides.centre,
        neighbour: guides.neighbour,
        starts,
        camera: &shared.camera,
        camera_index: CAMERA_INDEX,
        guide_stats: shared.stats.whole(),
        width,
        height,
        params: PassParams::default(),
    };
    let outputs = GpuLevelOutputs {
        vectors: vectors.whole(),
        costs: costs.whole(),
    };
    let queued = run_level_search(client, level, &inputs, &outputs);
    queued.expect("the level search queues");

    let words: Vec<i32> = client.read(&vectors).expect("read the vectors");
    let field = VectorField::from_words(grid.blocks_x, grid.blocks_y, &words);
    let costs = client.read(&costs).expect("read the costs");

    SearchResult {
        vectors,
        field,
        costs,
    }
}

/// Runs the coarse level and levels 1 to 3 on rust-gpu, each level seeded by the one before.
fn levels_on_rust_gpu(case: &LevelsCase) -> Vec<LevelRun> {
    let client = test_gpu_client();
    let width = case.centre.width;
    let height = case.centre.height;
    let centre_plane = client
        .upload_read_only(&case.centre.samples)
        .expect("upload the centre");
    let neighbour_plane = client
        .upload_read_only(&case.neighbour.samples)
        .expect("upload the neighbour");
    let mut models = JUNK_CAMERA.to_vec();
    models.extend_from_slice(case.camera);
    let words = stats_words(case.v, case.area);
    let shared = SharedInputs {
        camera: client.upload_read_only(&models).expect("upload the camera"),
        stats: client.upload_read_only(&words).expect("upload the stats"),
    };

    let mut guides = Vec::with_capacity(LEVELS.len());
    for level in &LEVELS {
        let centre = rust_gpu_guide(&client, &centre_plane, width, height, level);
        let neighbour = rust_gpu_guide(&client, &neighbour_plane, width, height, level);
        guides.push(GuidePlanes { centre, neighbour });
    }

    let first = &guides[0];
    let centre_coarse = rust_gpu_coarse_guide(&client, &first.centre.buffer, width, height);
    let neighbour_coarse = rust_gpu_coarse_guide(&client, &first.neighbour.buffer, width, height);
    let coarse_size = coarse_dims(width, height);
    let coarse_guides = LevelGuides {
        centre: &centre_coarse.buffer,
        neighbour: &neighbour_coarse.buffer,
    };
    let coarse = search_one_level(
        &client,
        &COARSE,
        coarse_guides,
        GpuLevelStarts::Coarse,
        &shared,
        coarse_size,
    );

    let mut runs = vec![LevelRun {
        level: COARSE,
        centre: centre_coarse.plane,
        neighbour: neighbour_coarse.plane,
        parent: None,
        field: coarse.field,
        costs: coarse.costs,
    }];
    let mut parent_vectors = coarse.vectors;
    for (index, (level, level_planes)) in LEVELS.iter().zip(guides).enumerate() {
        let starts = if index == 0 {
            GpuLevelStarts::Camera {
                seeds: None,
                coarse: Some(&parent_vectors),
            }
        } else {
            GpuLevelStarts::Parent(&parent_vectors)
        };
        let level_guides = LevelGuides {
            centre: &level_planes.centre.buffer,
            neighbour: &level_planes.neighbour.buffer,
        };
        let result = search_one_level(&client, level, level_guides, starts, &shared, (width, height));
        let parent = runs.last().map(|run| run.field.clone());

        runs.push(LevelRun {
            level: *level,
            centre: level_planes.centre.plane,
            neighbour: level_planes.neighbour.plane,
            parent,
            field: result.field,
            costs: result.costs,
        });
        parent_vectors = result.vectors;
    }

    runs
}

#[test]
fn whole_pixel_pan_is_found_at_every_level_on_rust_gpu() {
    check_whole_pixel_pan_is_found_at_every_level(levels_on_rust_gpu);
}

#[test]
fn kernel_matches_host_reference_on_rust_gpu() {
    check_levels_match_host(levels_on_rust_gpu, ON_THE_COARSE_GRID);
}

#[test]
fn kernel_matches_host_reference_off_the_coarse_grid_on_rust_gpu() {
    check_levels_match_host(levels_on_rust_gpu, OFF_THE_COARSE_GRID);
}

#[test]
fn whole_coarse_pixel_pan_is_found_by_the_coarse_level_on_rust_gpu() {
    check_whole_coarse_pixel_pan_is_found_by_the_coarse_level(levels_on_rust_gpu);
}

#[test]
fn clumped_flat_does_not_lock_to_grain_on_rust_gpu() {
    check_clumped_flat_does_not_lock_to_grain(levels_on_rust_gpu);
}

#[test]
fn levels_on_a_tiny_odd_frame_on_rust_gpu() {
    check_levels_on_a_tiny_odd_frame(levels_on_rust_gpu);
}

/// One production entry of the level search, its level and where its search starts.
#[derive(Clone, Copy)]
struct SearchCase {
    /// The level searched.
    level: LevelSpec,
    /// Where each block's search starts.
    starts: SearchStarts,
}

impl fmt::Display for SearchCase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let block = self.level.block;
        let radius = self.level.radius;
        write!(formatter, "{block} px r{radius} from {:?}", self.starts)
    }
}

/// Every level and set of starts production searches.
const SEARCH_CASES: [SearchCase; 6] = [
    SearchCase {
        level: COARSE,
        starts: SearchStarts::Coarse,
    },
    SearchCase {
        level: COARSE_STEP,
        starts: SearchStarts::Coarse,
    },
    SearchCase {
        level: LEVELS[0],
        starts: SearchStarts::Camera {
            seeded: false,
            parented: true,
        },
    },
    SearchCase {
        level: LEVELS[0],
        starts: SearchStarts::Camera {
            seeded: true,
            parented: true,
        },
    },
    SearchCase {
        level: LEVELS[1],
        starts: SearchStarts::Parent,
    },
    SearchCase {
        level: LEVELS[2],
        starts: SearchStarts::Parent,
    },
];

/// The frame shapes every parity test runs, [MOTION_PARITY_SIZES] then [TINY_ODD_FRAME].
fn parity_sizes() -> Vec<(u32, u32)> {
    let mut sizes = MOTION_PARITY_SIZES.to_vec();
    sizes.push(TINY_ODD_FRAME);

    sizes
}

/// A grained fBm pair [PARITY_PAN] apart, at full and coarse resolution.
struct ParityFrames {
    /// The centre frame.
    centre: Plane,
    /// The neighbour frame.
    neighbour: Plane,
    /// The centre frame averaged down to the coarse guide's size.
    coarse_centre: Plane,
    /// The neighbour frame averaged down to the coarse guide's size.
    coarse_neighbour: Plane,
    /// The pair stats words.
    stats: Vec<u32>,
}

fn parity_frames(width: u32, height: u32) -> ParityFrames {
    let plates = fbm_frames(width, height, &[(0, 0), PARITY_PAN]);
    let centre_grain = grain(width, height, GRAIN_SIGMA, 0.0, 51);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, 0.0, 52);
    let centre = add(&plates[0], &centre_grain);
    let neighbour = add(&plates[1], &neighbour_grain);
    let (v, area) = grain_stats(&centre_grain);
    let coarse_centre = host_downsample(&centre);
    let coarse_neighbour = host_downsample(&neighbour);

    ParityFrames {
        centre,
        neighbour,
        coarse_centre,
        coarse_neighbour,
        stats: stats_words(v, area),
    }
}

/// `blocks` hashed vectors, each within `spread` of `centre` on both axes.
fn hashed_vectors(blocks: u64, centre: [i32; 2], spread: i32, seed: u32) -> Vec<i32> {
    let values = hashed_values(blocks as usize * 2, seed);
    let span = (2 * spread + 1) as f32;

    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let offset = (value * span) as i32 - spread;
            centre[index % 2] + offset
        })
        .collect()
}

/// Everything one parity search reads, the same on both backends.
struct SearchInputs<'a> {
    /// The centre guide.
    centre: &'a Plane,
    /// The neighbour guide.
    neighbour: &'a Plane,
    /// [JUNK_CAMERA] then [ZOOM_PAN_CAMERA].
    models: Vec<f32>,
    /// The pair stats words.
    stats: &'a [u32],
    /// The parent field, two `i32` words per block of the parent grid.
    parent: Vec<i32>,
    /// One extra start per block, two `i32` words each.
    seeds: Vec<i32>,
}

fn search_inputs<'a>(frames: &'a ParityFrames, case: &SearchCase) -> SearchInputs<'a> {
    let coarse = case.starts == SearchStarts::Coarse;
    let (centre, neighbour) = if coarse {
        (&frames.coarse_centre, &frames.coarse_neighbour)
    } else {
        (&frames.centre, &frames.neighbour)
    };

    let grid = PassGrid::for_level(centre.width, centre.height, &case.level);
    let parent_blocks_x = grid.blocks_x.div_ceil(2);
    let parent_blocks_y = grid.blocks_y.div_ceil(2);
    let parent_blocks = u64::from(parent_blocks_x * parent_blocks_y);
    let parented = matches!(case.starts, SearchStarts::Camera { .. });
    // A level-1 parent is a coarse vector, which the search scales by 4.
    let (parent_centre, parent_spread) = if parented { ([1, 0], 1) } else { ([3, -2], 2) };
    let mut models = JUNK_CAMERA.to_vec();
    models.extend_from_slice(&ZOOM_PAN_CAMERA);

    SearchInputs {
        centre,
        neighbour,
        models,
        stats: &frames.stats,
        parent: hashed_vectors(parent_blocks, parent_centre, parent_spread, 0x2a7),
        seeds: hashed_vectors(grid.blocks(), [3, -2], 3, 0x5e3),
    }
}

/// One search's vector bits and costs.
struct SearchOutputs {
    /// Two words per block, the vector's bits.
    vectors: Vec<u32>,
    /// Each block's winning SSD.
    costs: Vec<f32>,
}

fn cubecl_search(client: &Client, inputs: &SearchInputs, case: &SearchCase) -> SearchOutputs {
    let (width, height) = (inputs.centre.width, inputs.centre.height);
    let grid = PassGrid::for_level(width, height, &case.level);
    let blocks = grid.blocks() as usize;
    let word = size_of::<i32>();
    let parent_bytes = i32::as_bytes(&inputs.parent);
    let seeds_bytes = i32::as_bytes(&inputs.seeds);
    let stats_bytes = u32::as_bytes(inputs.stats);
    let centre = upload(client, &inputs.centre.samples);
    let neighbour = upload(client, &inputs.neighbour.samples);
    let camera = upload(client, &inputs.models);
    let stats = client.create_from_slice(stats_bytes);
    let parent = client.create_from_slice(parent_bytes);
    let seeds = client.create_from_slice(seeds_bytes);
    let unused = client.empty(word);
    let vectors = client.empty(blocks * 2 * word);
    let costs = client.empty(blocks * word);

    let starts = match case.starts {
        SearchStarts::Coarse => LevelStarts::Coarse,
        SearchStarts::Camera { seeded, parented } => LevelStarts::Camera {
            seeds: seeded.then_some(&seeds),
            coarse: parented.then_some(&parent),
        },
        SearchStarts::Parent => LevelStarts::Parent(&parent),
    };
    let level_inputs = LevelInputs {
        centre: &centre,
        neighbour: &neighbour,
        starts,
        unused: &unused,
        camera: &camera,
        camera_index: CAMERA_INDEX,
        guide_stats: &stats,
        width,
        height,
        params: PassParams::default(),
    };
    let level_outputs = LevelOutputs {
        vectors: &vectors,
        costs: &costs,
    };
    let launched = cubecl_level_search(client, &case.level, &level_inputs, &level_outputs);
    launched.expect("the CubeCL level search launches");

    let vector_words = read_cubecl_u32(client, &vectors);
    let cost_values = read_cubecl(client, costs);

    SearchOutputs {
        vectors: vector_words[..blocks * 2].to_vec(),
        costs: cost_values[..blocks].to_vec(),
    }
}

fn rust_gpu_search(client: &GpuClient, inputs: &SearchInputs, case: &SearchCase) -> SearchOutputs {
    let (width, height) = (inputs.centre.width, inputs.centre.height);
    let grid = PassGrid::for_level(width, height, &case.level);
    let blocks = grid.blocks();
    let centre = client
        .upload_read_only(&inputs.centre.samples)
        .expect("upload the centre");
    let neighbour = client
        .upload_read_only(&inputs.neighbour.samples)
        .expect("upload the neighbour");
    let camera = client
        .upload_read_only(&inputs.models)
        .expect("upload the camera");
    let stats = client.upload_read_only(inputs.stats).expect("upload the stats");
    let parent = client
        .upload_read_only(&inputs.parent)
        .expect("upload the parent");
    let seeds = client.upload_read_only(&inputs.seeds).expect("upload the seeds");
    let vectors = client
        .alloc(blocks * 2 * WORD_BYTES)
        .expect("allocate the vectors");
    let costs = client.alloc(blocks * WORD_BYTES).expect("allocate the costs");

    let starts = match case.starts {
        SearchStarts::Coarse => GpuLevelStarts::Coarse,
        SearchStarts::Camera { seeded, parented } => GpuLevelStarts::Camera {
            seeds: seeded.then_some(&seeds),
            coarse: parented.then_some(&parent),
        },
        SearchStarts::Parent => GpuLevelStarts::Parent(&parent),
    };
    let level_inputs = GpuLevelInputs {
        centre: &centre,
        neighbour: &neighbour,
        starts,
        camera: &camera,
        camera_index: CAMERA_INDEX,
        guide_stats: stats.whole(),
        width,
        height,
        params: PassParams::default(),
    };
    let level_outputs = GpuLevelOutputs {
        vectors: vectors.whole(),
        costs: costs.whole(),
    };
    let queued = run_level_search(client, &case.level, &level_inputs, &level_outputs);
    queued.expect("the level search queues");

    SearchOutputs {
        vectors: client.read(&vectors).expect("read the vectors"),
        costs: client.read(&costs).expect("read the costs"),
    }
}

/// Compares the costs bit for bit where kernels are bit-exact, and elsewhere only the blocks
/// whose vectors agree.
fn assert_costs_parity(api: GpuApi, label: &str, expected: &SearchOutputs, got: &SearchOutputs) {
    if is_bit_exact(api) {
        assert_sum_parity(api, label, &expected.costs, &got.costs);
        return;
    }

    let expected_vectors = expected.vectors.chunks(2);
    let got_vectors = got.vectors.chunks(2);
    let agreeing = expected_vectors
        .zip(got_vectors)
        .map(|(expected, got)| expected == got);
    let pairs = expected.costs.iter().zip(&got.costs).zip(agreeing);
    let (kept_expected, kept_got): (Vec<f32>, Vec<f32>) = pairs
        .filter(|(_, agrees)| *agrees)
        .map(|((expected, got), _)| (*expected, *got))
        .unzip();
    assert_sum_parity(api, label, &kept_expected, &kept_got);
}

#[test]
fn every_level_search_entry_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    for (width, height) in parity_sizes() {
        let frames = parity_frames(width, height);

        for case in &SEARCH_CASES {
            let inputs = search_inputs(&frames, case);

            let expected = cubecl_search(&cubecl, &inputs, case);
            let got = rust_gpu_search(&gpu, &inputs, case);

            let vectors_label = format!("{width}x{height} {case} vectors");
            assert_vectors_parity(api, &vectors_label, &expected.vectors, &got.vectors);

            let costs_label = format!("{width}x{height} {case} costs");
            assert_costs_parity(api, &costs_label, &expected, &got);
        }
    }
}

#[test]
fn parity_covers_every_level_search_entry() {
    let mut covered = Vec::new();
    for case in &SEARCH_CASES {
        let variant = search_variant(&case.level, case.starts).expect("every case has an entry");
        covered.push(variant.kernel.name);
    }

    let mut every_entry: Vec<&str> = SEARCH_VARIANTS
        .iter()
        .map(|variant| variant.kernel.name)
        .collect();
    let mut indexed: Vec<&str> = shader_index::ALL
        .iter()
        .map(|entry| entry.name)
        .filter(|name| name.starts_with("pass_level_search"))
        .collect();

    covered.sort_unstable();
    covered.dedup();
    every_entry.sort_unstable();
    indexed.sort_unstable();
    assert_eq!(covered.len(), SEARCH_CASES.len(), "every case runs its own entry");
    assert_eq!(covered, every_entry);
    assert_eq!(covered, indexed);
}

#[test]
fn starts_without_an_entry_are_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let frames = parity_frames(96, 64);
    let unparented = SearchCase {
        level: LEVELS[0],
        starts: SearchStarts::Camera {
            seeded: false,
            parented: false,
        },
    };
    let inputs = search_inputs(&frames, &unparented);
    let guide = gpu
        .upload_read_only(&inputs.centre.samples)
        .expect("upload the guide");
    let camera = gpu.upload_read_only(&inputs.models).expect("upload the camera");
    let stats = gpu.upload_read_only(inputs.stats).expect("upload the stats");
    let outputs = gpu.alloc(1024 * WORD_BYTES).expect("allocate the outputs");

    let level_inputs = GpuLevelInputs {
        centre: &guide,
        neighbour: &guide,
        starts: GpuLevelStarts::Camera {
            seeds: None,
            coarse: None,
        },
        camera: &camera,
        camera_index: CAMERA_INDEX,
        guide_stats: stats.whole(),
        width: 96,
        height: 64,
        params: PassParams::default(),
    };
    let level_outputs = GpuLevelOutputs {
        vectors: outputs.whole(),
        costs: outputs.whole(),
    };
    let queued = run_level_search(&gpu, &LEVELS[0], &level_inputs, &level_outputs);

    assert!(
        matches!(queued, Err(GpuError::MissingVariant { .. })),
        "level 1 always starts from the coarse field, got {queued:?}"
    );
}

#[test]
fn a_cost_range_shorter_than_the_grid_is_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let frames = parity_frames(96, 64);
    let case = SEARCH_CASES[5];
    let inputs = search_inputs(&frames, &case);
    let grid = PassGrid::for_level(96, 64, &case.level);
    let guide = gpu
        .upload_read_only(&inputs.centre.samples)
        .expect("upload the guide");
    let camera = gpu.upload_read_only(&inputs.models).expect("upload the camera");
    let stats = gpu.upload_read_only(inputs.stats).expect("upload the stats");
    let parent = gpu.upload_read_only(&inputs.parent).expect("upload the parent");
    let vector_bytes = grid.blocks() * 2 * WORD_BYTES;
    let vectors = gpu.alloc(vector_bytes).expect("allocate the vectors");
    let short_bytes = (grid.blocks() - 1) * WORD_BYTES;
    let costs = gpu.alloc(short_bytes).expect("allocate the short costs");

    let level_inputs = GpuLevelInputs {
        centre: &guide,
        neighbour: &guide,
        starts: GpuLevelStarts::Parent(&parent),
        camera: &camera,
        camera_index: CAMERA_INDEX,
        guide_stats: stats.whole(),
        width: 96,
        height: 64,
        params: PassParams::default(),
    };
    let level_outputs = GpuLevelOutputs {
        vectors: vectors.whole(),
        costs: costs.whole(),
    };
    let queued = run_level_search(&gpu, &case.level, &level_inputs, &level_outputs);

    assert!(
        matches!(queued, Err(GpuError::LaunchMismatch { .. })),
        "a range one word short cannot hold every block's cost, got {queued:?}"
    );
}
