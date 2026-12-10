use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::gpu::parity::{
    FieldBound,
    assert_fma_field_parity,
    assert_sum_parity,
    cubecl_client,
    is_bit_exact,
    read_cubecl,
    read_cubecl_u32,
};
use crate::gpu::{BufferRange, GpuApi, GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::gpu::pass::PassRingBuffers;
use crate::motion::gpu::pass::fine::{GpuFineInputs, run_fine, run_recalculate, run_subpixel};
use crate::motion::gpu::pass::guide::{GpuLevelGuide, run_downsample};
use crate::motion::gpu::pass::search::{GpuLevelInputs, GpuLevelOutputs, GpuLevelStarts, run_level_search};
use crate::motion::gpu::pass::stats::{
    GpuLevel3Inputs,
    GpuQuickInputs,
    GpuStatsScratch,
    run_level3_stats,
    run_quick_noise,
};
use crate::motion::pass::fine::{
    FineInputs,
    run_recalculate as cubecl_recalculate,
    run_subpixel as cubecl_subpixel,
};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::coarse_dims;
use crate::motion::pass::params::{COARSE, FINE, LEVEL3, LEVELS, LevelSpec, PassParams};
use crate::motion::pass::ring::{PAIR_STATS_WORDS, PassRing, RingLayout};
use crate::motion::pass::tests::fine::{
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
use crate::motion::pass::tests::fixtures::{GRAIN_SIGMA, add, fbm_frames, fbm_frames_at, grain};
use crate::motion::pass::tests::reference::{Plane, VectorField, host_recalculate, is_motion_edge};
use crate::motion::pass::tests::stats::{camera_models, uniform_field};
use crate::motion::tests::gpu::{MOTION_PARITY_SIZES, assert_vectors_parity, gpu_align};
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::{hashed_unit, upload};

/// The workgroup size of the grain stats' scope and finish in the twins.
const STATS_THREADS: u32 = 1024;

/// How far a recalculated cost may stray from CubeCL's, about four times the largest gap seen.
pub(super) const RECALC_COST_BOUND: [FieldBound; 1] = [FieldBound::relative(6.0e-7)];

/// How far a sub-pixel offset word may stray from CubeCL's.
///
/// Offsets sit near zero, so the floor is a millionth of a pixel.
const SUBPIXEL_OFFSET_BOUND: FieldBound = FieldBound::with_floor(1.0e-6, 1.0e-6);

/// The bounds of both words of a sub-pixel offset.
const SUBPIXEL_OFFSET_BOUNDS: [FieldBound; 2] = [SUBPIXEL_OFFSET_BOUND; 2];

/// The model of the camera within the uploaded models, after the junk camera.
const CAMERA_INDEX: u32 = 1;

/// A frame where the fine grid has two blocks a side and the level-3 grid one.
const TINY_FRAME: (u32, u32) = (9, 9);

/// A frame whose sides are not multiples of any block size.
const ODD_FRAME: (u32, u32) = (37, 23);

/// The whole-pixel pan between the recalculation's parity frames.
const PARITY_PAN: [i32; 2] = [3, -2];

/// How far a moved level-3 block of the parity parent sits from [PARITY_PAN].
const PARENT_MISS: [i32; 2] = [2, -2];

/// The draw under which a level-3 block of the parity parent moves by [PARENT_MISS].
///
/// Draws fall between 0.2 and 0.8, so about one block in three moves.
const PARENT_MISS_DRAW: f32 = 0.4;

/// The fractional pan between the sub-pixel parity frames.
const SUBPIXEL_PAN: (f64, f64) = (2.4, -1.3);

/// The whole-pixel vector of the sub-pixel parity field away from its edges.
const SUBPIXEL_VECTOR: [i32; 2] = [2, -1];

/// The draw under which a fine block of the sub-pixel parity field moves off [SUBPIXEL_VECTOR].
///
/// Draws fall between 0.2 and 0.8, so about one block in six moves.
const EDGE_DRAW: f32 = 0.3;

/// How far one moved fine block of the sub-pixel parity field reaches either side.
const EDGE_REACH: i32 = 3;

/// The value every ring word the parity runs never fill holds, so a read of the wrong slice shows.
const FILLER: f32 = -7.25;

/// The frame shapes every parity test runs, [MOTION_PARITY_SIZES] then the small odd frames.
fn parity_sizes() -> Vec<(u32, u32)> {
    let mut sizes = MOTION_PARITY_SIZES.to_vec();
    sizes.push(ODD_FRAME);
    sizes.push(TINY_FRAME);

    sizes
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
            costs: &self.costs,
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
    let mut parent = coarse_search.run(client, &COARSE, GpuLevelStarts::Coarse);

    for (index, (level, level_guides)) in LEVELS.iter().zip(guides).enumerate() {
        let starts = if index == 0 {
            GpuLevelStarts::Camera {
                seeds: None,
                coarse: Some(&parent),
            }
        } else {
            GpuLevelStarts::Parent(&parent)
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
    fn run(&self, client: &GpuClient, level: &LevelSpec, starts: GpuLevelStarts) -> GpuBuffer {
        let (width, height) = self.size;
        let grid = PassGrid::for_level(width, height, level);
        let blocks = grid.blocks();
        let vectors = client
            .alloc(blocks * 2 * WORD_BYTES)
            .expect("allocate the vectors");
        let costs = client.alloc(blocks * WORD_BYTES).expect("allocate the costs");

        let inputs = GpuLevelInputs {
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
        let outputs = GpuLevelOutputs {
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
    let scratch = GpuStatsScratch::new(&client, width, height, STATS_THREADS).expect("allocate the scratch");
    let quick = GpuQuickInputs {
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

    let level3 = GpuLevel3Inputs {
        vectors: &parent,
        centre: &fine_guides.centre.buffer,
        neighbour: &fine_guides.neighbour.buffer,
        width,
        height,
    };
    let level3_queued = run_level3_stats(&client, &level3, &scratch, stats);
    level3_queued.expect("the level-3 stats queue");

    let inputs = GpuFineInputs {
        parent: &parent,
        centre: &fine_guides.centre.buffer,
        neighbour: &fine_guides.neighbour.buffer,
        width,
        height,
        params,
    };
    let ring_buffers = ring.buffers();
    let fine_queued = run_fine(&client, &inputs, &ring_buffers, CENTRE_SLOT, LAG);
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

/// One fine parity case's guides and the words the kernel reads from the ring.
struct FineParityInputs {
    /// The centre guide.
    centre: Plane,
    /// The neighbour guide.
    neighbour: Plane,
    /// The level-3 field, two `i32` words per block.
    parent: Vec<i32>,
    /// The fine field, two `i32` words per block.
    vectors: Vec<i32>,
    /// The pair stats words.
    stats: Vec<f32>,
}

/// The pair stats words with the level-3 `v` and `area`, and quick values the kernels must not
/// read.
fn pair_stats(v: f32, area: f32) -> Vec<f32> {
    let quick_v = v * 10.0;
    let quick_area = area * 10.0;

    vec![quick_v, quick_area, v, area, 0.0]
}

/// The level-3 field at [PARITY_PAN], with a hashed share of its blocks moved by [PARENT_MISS].
fn mixed_parent(width: u32, height: u32) -> VectorField {
    let mut field = uniform_field(width, height, PARITY_PAN);
    for (index, entry) in field.vectors.iter_mut().enumerate() {
        let draw = hashed_unit(index as u32, 0x3c1);
        if draw < PARENT_MISS_DRAW {
            entry[0] += PARENT_MISS[0];
            entry[1] += PARENT_MISS[1];
        }
    }

    field
}

/// The fine field at [SUBPIXEL_VECTOR], with a hashed share of its blocks moved up to
/// [EDGE_REACH] px along both axes.
fn edged_field(width: u32, height: u32) -> VectorField {
    let grid = PassGrid::for_level(width, height, &FINE);
    let blocks = grid.blocks() as u32;

    let span = (2 * EDGE_REACH + 1) as u32;
    let mut vectors = Vec::with_capacity(blocks as usize);
    for index in 0..blocks {
        let draw = hashed_unit(index, 0x5e7);
        let shift = (index * 5 % span) as i32 - EDGE_REACH;
        let moved = draw < EDGE_DRAW;
        let offset = if moved { shift } else { 0 };
        vectors.push([SUBPIXEL_VECTOR[0] + offset, SUBPIXEL_VECTOR[1] - offset]);
    }

    VectorField {
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        vectors,
    }
}

/// Two fBm plates with fresh white grain each, and the fields one fine parity case reads.
///
/// The stats hold the grain's own variance and an area of one pixel.
fn parity_inputs(plates: &[Plane]) -> FineParityInputs {
    let width = plates[0].width;
    let height = plates[0].height;
    let centre_grain = grain(width, height, GRAIN_SIGMA, 0.0, 61);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, 0.0, 62);
    let parent = mixed_parent(width, height);
    let field = edged_field(width, height);
    let v = GRAIN_SIGMA * GRAIN_SIGMA;

    FineParityInputs {
        centre: add(&plates[0], &centre_grain),
        neighbour: add(&plates[1], &neighbour_grain),
        parent: parent.vectors.iter().flatten().copied().collect(),
        vectors: field.vectors.iter().flatten().copied().collect(),
        stats: pair_stats(v, 1.0),
    }
}

/// The recalculation's parity case, a pair [PARITY_PAN] apart.
fn recalc_inputs(width: u32, height: u32) -> FineParityInputs {
    let shift = (PARITY_PAN[0], PARITY_PAN[1]);
    let plates = fbm_frames(width, height, &[(0, 0), shift]);

    parity_inputs(&plates)
}

/// The sub-pixel refinement's parity case, a pair [SUBPIXEL_PAN] apart.
fn subpixel_inputs(width: u32, height: u32) -> FineParityInputs {
    let plates = fbm_frames_at(width, height, &[(0.0, 0.0), SUBPIXEL_PAN]);

    parity_inputs(&plates)
}

/// The ring words of every slice, with `slice` written at [CENTRE_SLOT] and [LAG] and [FILLER]
/// elsewhere.
fn ring_words<T: Copy>(total_bytes: u64, offset: usize, slice: &[T], filler: T) -> Vec<T> {
    let total = (total_bytes / WORD_BYTES) as usize;
    let start = offset / size_of::<T>();
    let mut words = vec![filler; total];
    words[start..start + slice.len()].copy_from_slice(slice);

    words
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

/// Which fine kernel a parity run queues.
#[derive(Clone, Copy)]
enum FineKernel {
    /// The recalculation, which writes the vectors and costs.
    Recalculate,
    /// The sub-pixel refinement, which writes the offsets.
    Subpixel,
}

fn cubecl_fine(client: &Client, inputs: &FineParityInputs, kernel: FineKernel) -> FineOutputs {
    let (width, height) = (inputs.centre.width, inputs.centre.height);
    let fine_grid = PassGrid::for_level(width, height, &FINE);
    let blocks = fine_grid.blocks() as usize;
    let mut ring = PassRing::new(client, fine_grid, RING_REACH, RING_DEPTH);
    let layout = ring.layout().clone();
    let vector_offset = layout.vector_offset(CENTRE_SLOT, LAG);
    let stats_offset = layout.stats_offset(CENTRE_SLOT, LAG);
    let vector_total = layout.vector_bytes();
    let stats_total = layout.stats_bytes();
    let vector_words = ring_words(vector_total, vector_offset, &inputs.vectors, 0);
    let stats_words = ring_words(stats_total, stats_offset, &inputs.stats, FILLER);
    let vector_bytes = i32::as_bytes(&vector_words);
    ring.vectors = client.create_from_slice(vector_bytes);
    ring.stats = upload(client, &stats_words);

    let centre = upload(client, &inputs.centre.samples);
    let neighbour = upload(client, &inputs.neighbour.samples);
    let parent_bytes = i32::as_bytes(&inputs.parent);
    let parent: Handle = client.create_from_slice(parent_bytes);
    let fine_inputs = FineInputs {
        parent: &parent,
        centre: &centre,
        neighbour: &neighbour,
        width,
        height,
        params: PassParams::default(),
    };
    let launched = match kernel {
        FineKernel::Recalculate => cubecl_recalculate(client, &fine_inputs, &ring, CENTRE_SLOT, LAG),
        FineKernel::Subpixel => cubecl_subpixel(client, &fine_inputs, &ring, CENTRE_SLOT, LAG),
    };
    launched.expect("the CubeCL fine kernel launches");

    let vector_words = read_cubecl_u32(client, &ring.vectors);
    let costs = ring.costs.clone();
    let offsets = ring.offsets.clone();
    let cost_words = read_cubecl(client, costs);
    let offset_words = read_cubecl(client, offsets);
    let cost_offset = layout.cost_offset(CENTRE_SLOT, LAG);

    FineOutputs {
        vectors: slice_words(&vector_words, vector_offset, blocks * 2),
        costs: slice_words(&cost_words, cost_offset, blocks),
        offsets: slice_words(&offset_words, vector_offset, blocks * 2),
    }
}

fn rust_gpu_fine(client: &GpuClient, inputs: &FineParityInputs, kernel: FineKernel) -> FineOutputs {
    let (width, height) = (inputs.centre.width, inputs.centre.height);
    let fine_grid = PassGrid::for_level(width, height, &FINE);
    let blocks = fine_grid.blocks() as usize;
    let layout = ring_layout(client, width, height);
    let vector_offset = layout.vector_offset(CENTRE_SLOT, LAG);
    let stats_offset = layout.stats_offset(CENTRE_SLOT, LAG);
    let vector_total = layout.vector_bytes();
    let stats_total = layout.stats_bytes();
    let vector_words = ring_words(vector_total, vector_offset, &inputs.vectors, 0);
    let stats_words = ring_words(stats_total, stats_offset, &inputs.stats, FILLER);
    let ring = GpuRing::filled(client, layout, &vector_words, &stats_words);

    let centre = client
        .upload_read_only(&inputs.centre.samples)
        .expect("upload the centre");
    let neighbour = client
        .upload_read_only(&inputs.neighbour.samples)
        .expect("upload the neighbour");
    let parent = client
        .upload_read_only(&inputs.parent)
        .expect("upload the parent");
    let fine_inputs = GpuFineInputs {
        parent: &parent,
        centre: &centre,
        neighbour: &neighbour,
        width,
        height,
        params: PassParams::default(),
    };
    let ring_buffers = ring.buffers();
    let queued = match kernel {
        FineKernel::Recalculate => run_recalculate(client, &fine_inputs, &ring_buffers, CENTRE_SLOT, LAG),
        FineKernel::Subpixel => run_subpixel(client, &fine_inputs, &ring_buffers, CENTRE_SLOT, LAG),
    };
    queued.expect("the fine kernel queues");

    ring.read_slice(client, blocks)
}

/// Compares every cost within [RECALC_COST_BOUND] on Vulkan, and elsewhere only the blocks whose
/// vectors agree.
fn assert_costs_parity(api: GpuApi, label: &str, expected: &FineOutputs, got: &FineOutputs) {
    if is_bit_exact(api) {
        assert_fma_field_parity(api, label, &expected.costs, &got.costs, &RECALC_COST_BOUND);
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

/// How many fine blocks the recalculation searches and keeps on the host.
struct ThresholdSides {
    /// Blocks whose inherited SSD exceeds the threshold.
    searched: usize,
    /// Blocks that keep the inherited vector.
    kept: usize,
}

fn threshold_sides(inputs: &FineParityInputs) -> ThresholdSides {
    let (width, height) = (inputs.centre.width, inputs.centre.height);
    let level3_grid = PassGrid::for_level(width, height, &LEVEL3);
    let parent = VectorField::from_words(level3_grid.blocks_x, level3_grid.blocks_y, &inputs.parent);
    let v = inputs.stats[LEVEL3_V_WORD];
    let area = inputs.stats[LEVEL3_AREA_WORD];
    let params = PassParams::default();

    let host = host_recalculate(&inputs.centre, &inputs.neighbour, &parent, v, area, &params);
    let searched = host.searched.iter().filter(|searched| **searched).count();
    let blocks = host.searched.len();

    ThresholdSides {
        searched,
        kept: blocks - searched,
    }
}

#[test]
fn recalculation_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    let mut searched = 0;
    let mut kept = 0;
    for (width, height) in parity_sizes() {
        let inputs = recalc_inputs(width, height);
        let sides = threshold_sides(&inputs);
        searched += sides.searched;
        kept += sides.kept;

        let expected = cubecl_fine(&cubecl, &inputs, FineKernel::Recalculate);
        let got = rust_gpu_fine(&gpu, &inputs, FineKernel::Recalculate);

        let vectors_label = format!("{width}x{height} recalculated vectors");
        assert_vectors_parity(api, &vectors_label, &expected.vectors, &got.vectors);

        let costs_label = format!("{width}x{height} recalculated costs");
        assert_costs_parity(api, &costs_label, &expected, &got);
    }

    assert!(searched > 0, "no workgroup searched");
    assert!(kept > 0, "every workgroup searched");
}

/// How many fine blocks take each Lucas-Kanade window.
struct WindowCounts {
    /// Blocks on a motion edge, which take the narrow window.
    narrow: usize,
    /// Blocks inside a moving region, which take the wide window.
    wide: usize,
}

fn window_counts(field: &VectorField) -> WindowCounts {
    let edge_px = PassParams::default().lk_edge_px;

    let mut narrow = 0;
    for block_y in 0..field.blocks_y as i32 {
        for block_x in 0..field.blocks_x as i32 {
            if is_motion_edge(field, block_x, block_y, edge_px) {
                narrow += 1;
            }
        }
    }

    let blocks = field.vectors.len();

    WindowCounts {
        narrow,
        wide: blocks - narrow,
    }
}

#[test]
fn subpixel_matches_cubecl() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let api = gpu.api();

    let mut narrow = 0;
    let mut wide = 0;
    for (width, height) in parity_sizes() {
        let inputs = subpixel_inputs(width, height);
        let fine_grid = PassGrid::for_level(width, height, &FINE);
        let field = VectorField::from_words(fine_grid.blocks_x, fine_grid.blocks_y, &inputs.vectors);
        let counts = window_counts(&field);
        narrow += counts.narrow;
        wide += counts.wide;

        let expected = cubecl_fine(&cubecl, &inputs, FineKernel::Subpixel);
        let got = rust_gpu_fine(&gpu, &inputs, FineKernel::Subpixel);

        let label = format!("{width}x{height} sub-pixel offsets");
        assert_fma_field_parity(
            api,
            &label,
            &expected.offsets,
            &got.offsets,
            &SUBPIXEL_OFFSET_BOUNDS,
        );
    }

    assert!(narrow > 0, "no block took the narrow window");
    assert!(wide > 0, "no block took the wide window");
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
    let inputs = GpuFineInputs {
        parent: &guide,
        centre: &guide,
        neighbour: &guide,
        width,
        height,
        params,
    };
    let ring_buffers = ring.buffers();

    let queued = run_recalculate(&gpu, &inputs, &ring_buffers, CENTRE_SLOT, LAG);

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
    let inputs = GpuFineInputs {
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
