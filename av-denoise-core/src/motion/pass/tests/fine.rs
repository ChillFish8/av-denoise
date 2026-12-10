use cubecl::prelude::*;
use cubecl::server::Handle;

use super::fixtures::{GRAIN_SIGMA, add, fbm_frames, fbm_frames_at, grain};
use super::levels::{JUNK_CAMERA, gpu_guide, read_f32, read_i32, upload};
use super::reference::{Affine, Plane, VectorField, host_recalculate, host_subpixel, translation};
use super::stats::jittered_field;
use crate::motion::pass::fine::{FineInputs, run_fine};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{FINE, LEVEL3, LEVELS, PassParams};
use crate::motion::pass::ring::{PAIR_STATS_WORDS, PassRing};
use crate::motion::pass::search::{LevelInputs, LevelOutputs, LevelStarts, run_level_search};
use crate::motion::pass::stats::{
    Level3Inputs,
    QuickInputs,
    StatsScratch,
    run_level3_stats,
    run_quick_noise,
};
use crate::testing::test_client;

/// The centre slot the tests write, away from the first so slice offsets matter.
pub(super) const CENTRE_SLOT: u32 = 1;

/// The lag the tests write, away from the first slice so slice offsets matter.
pub(super) const LAG: i32 = -1;

/// The centre slots of the tests' rings.
pub(super) const RING_DEPTH: u32 = 3;

/// The frames the tests' rings reach either side of a centre.
pub(super) const RING_REACH: u32 = 2;

/// The pair stats word holding the level-3 grain variance `v`.
pub(super) const LEVEL3_V_WORD: usize = 2;

/// The pair stats word holding the level-3 grain area.
pub(super) const LEVEL3_AREA_WORD: usize = 3;

/// A frame pair and the level-3 field the fine level starts from.
pub(super) struct FineCase<'a> {
    /// The centre frame.
    pub centre: &'a Plane,
    /// The neighbour frame.
    pub neighbour: &'a Plane,
    /// The camera model, which the levels read as the model after [JUNK_CAMERA].
    pub camera: &'a Affine,
    /// The level-3 field, or `None` to search the levels for one.
    pub parent: Option<&'a VectorField>,
}

/// Runs the pass up to the fine level of a frame pair on the GPU, writing one ring slice.
///
/// Without a parent the levels search the pair, seeded by the camera. The grain stats come from
/// the quick estimate and the level-3 measurement.
pub(super) type FineRunner = fn(&FineCase) -> FineRun;

/// The fine level's results for one pair, and the inputs it read.
pub(super) struct FineRun {
    /// The centre frame's blur 1.0 guide.
    pub centre: Plane,
    /// The neighbour frame's blur 1.0 guide.
    pub neighbour: Plane,
    /// The level-3 field the fine level started from.
    pub parent: VectorField,
    /// The pair's level-3 grain variance.
    pub v: f32,
    /// The pair's level-3 grain area.
    pub area: f32,
    /// The fine field.
    pub field: VectorField,
    /// Each fine block's match cost.
    pub costs: Vec<f32>,
    /// Each fine block's sub-pixel offset.
    pub offsets: Vec<[f32; 2]>,
}

impl FineRun {
    /// The inherited SSD above which the recalculation searches a block.
    fn threshold(&self, params: &PassParams) -> f32 {
        let block_pixels = (FINE.block * FINE.block) as f32;
        let spread = (8.0 * block_pixels * self.area).sqrt();

        2.0 * self.v * block_pixels + params.recalc_k * self.v * spread
    }
}

/// The words of one ring slice, starting `offset` bytes in.
pub(super) fn slice_words<T: Copy>(words: &[T], offset: usize, count: usize) -> Vec<T> {
    let start = offset / size_of::<T>();

    words[start..start + count].to_vec()
}

/// Runs the pass up to the fine level on CubeCL, writing one ring slice.
///
/// Without a parent levels 1 to 3 search the pair, seeded by the camera.
fn fine_on_cubecl(case: &FineCase) -> FineRun {
    let client = test_client();
    let centre = case.centre;
    let neighbour = case.neighbour;
    let width = centre.width;
    let height = centre.height;
    let params = PassParams::default();
    let fine_grid = PassGrid::for_level(width, height, &FINE);
    let level3_grid = PassGrid::for_level(width, height, &LEVEL3);
    let ring = PassRing::new(&client, fine_grid, RING_REACH, RING_DEPTH);
    let stats_offset = ring.stats_offset(CENTRE_SLOT, LAG);
    let stats = ring.stats.clone().offset_start(stats_offset as u64);

    let centre_plane = upload(&client, &centre.samples);
    let neighbour_plane = upload(&client, &neighbour.samples);
    let mut models = JUNK_CAMERA.to_vec();
    models.extend_from_slice(case.camera);
    let camera_handle = upload(&client, &models);

    let mut guides: Vec<(Handle, Handle)> = Vec::new();
    let mut fine_planes: Option<(Plane, Plane)> = None;
    for level in &LEVELS {
        let (centre_guide, centre_samples) = gpu_guide(&client, &centre_plane, width, height, level);
        let (neighbour_guide, neighbour_samples) = gpu_guide(&client, &neighbour_plane, width, height, level);
        guides.push((centre_guide, neighbour_guide));
        fine_planes = Some((centre_samples, neighbour_samples));
    }

    let (fine_centre, fine_neighbour) = fine_planes.expect("three levels built guides");
    let (centre_guide, neighbour_guide) = guides.last().expect("three levels built guides");
    let scratch = StatsScratch::new(&client, width, height);
    let quick = QuickInputs {
        centre: centre_guide,
        neighbour: neighbour_guide,
        camera: &camera_handle,
        camera_index: 1,
        width,
        height,
        quantile: params.guide_quantile,
    };
    run_quick_noise(&client, &quick, &scratch, &stats).expect("quick noise failed");

    let parent_handle = match case.parent {
        Some(field) => {
            let words: Vec<i32> = field.vectors.iter().flatten().copied().collect();
            let bytes = i32::as_bytes(&words);
            client.create_from_slice(bytes)
        },
        None => search_levels(&client, &guides, &camera_handle, &stats, width, height),
    };

    let level3 = Level3Inputs {
        vectors: &parent_handle,
        centre: centre_guide,
        neighbour: neighbour_guide,
        width,
        height,
    };
    run_level3_stats(&client, &level3, &scratch, &stats).expect("level-3 stats failed");

    let inputs = FineInputs {
        parent: &parent_handle,
        centre: centre_guide,
        neighbour: neighbour_guide,
        width,
        height,
        params,
    };
    run_fine(&client, &inputs, &ring, CENTRE_SLOT, LAG).expect("fine level failed");

    let blocks = fine_grid.blocks() as usize;
    let parent_words = read_i32(&client, &parent_handle);
    let parent_field = VectorField::from_words(level3_grid.blocks_x, level3_grid.blocks_y, &parent_words);
    let stats_words = read_f32(&client, &ring.stats);
    let pair_stats = slice_words(&stats_words, stats_offset, PAIR_STATS_WORDS as usize);
    let vector_words = read_i32(&client, &ring.vectors);
    let vector_offset = ring.vector_offset(CENTRE_SLOT, LAG);
    let field_words = slice_words(&vector_words, vector_offset, blocks * 2);
    let field = VectorField::from_words(fine_grid.blocks_x, fine_grid.blocks_y, &field_words);
    let cost_words = read_f32(&client, &ring.costs);
    let cost_offset = ring.cost_offset(CENTRE_SLOT, LAG);
    let costs = slice_words(&cost_words, cost_offset, blocks);
    let offset_words = read_f32(&client, &ring.offsets);
    let offset_offset = ring.offset_offset(CENTRE_SLOT, LAG);
    let offset_pairs = slice_words(&offset_words, offset_offset, blocks * 2);
    let (pairs, _) = offset_pairs.as_chunks::<2>();
    let offsets = pairs.to_vec();

    FineRun {
        centre: fine_centre,
        neighbour: fine_neighbour,
        parent: parent_field,
        v: pair_stats[LEVEL3_V_WORD],
        area: pair_stats[LEVEL3_AREA_WORD],
        field,
        costs,
        offsets,
    }
}

/// Searches levels 1 to 3 without the coarse level, each seeded by the one before, and returns
/// the level-3 vectors.
fn search_levels(
    client: &Client,
    guides: &[(Handle, Handle)],
    camera: &Handle,
    stats: &Handle,
    width: u32,
    height: u32,
) -> Handle {
    let params = PassParams::default();
    let unused = client.empty(size_of::<i32>());

    let mut parent: Option<Handle> = None;
    for (level, (centre_guide, neighbour_guide)) in LEVELS.iter().zip(guides) {
        let grid = PassGrid::for_level(width, height, level);
        let blocks = grid.blocks() as usize;
        let vectors = client.empty(blocks * 2 * size_of::<i32>());
        let costs = client.empty(blocks * size_of::<f32>());
        let starts = match &parent {
            Some(parent) => LevelStarts::Parent(parent),
            None => LevelStarts::Camera {
                seeds: None,
                coarse: None,
            },
        };
        let inputs = LevelInputs {
            centre: centre_guide,
            neighbour: neighbour_guide,
            starts,
            unused: &unused,
            camera,
            camera_index: 1,
            guide_stats: stats,
            width,
            height,
            params,
        };
        let outputs = LevelOutputs {
            vectors: &vectors,
            costs: &costs,
        };
        run_level_search(client, level, &inputs, &outputs).expect("level search failed");
        parent = Some(vectors);
    }

    parent.expect("three levels ran")
}

/// Whether a fine block, moved by `motion`, stays at least `margin` px inside the frame.
fn is_interior(grid: &PassGrid, block_x: u32, block_y: u32, motion: [i32; 2], margin: i32) -> bool {
    let (origin_x, origin_y) = grid.block_origin(block_x, block_y);
    let block = FINE.block as i32;
    let low_x = origin_x.min(origin_x + motion[0]);
    let low_y = origin_y.min(origin_y + motion[1]);
    let high_x = origin_x.max(origin_x + motion[0]) + block;
    let high_y = origin_y.max(origin_y + motion[1]) + block;
    let fits_x = low_x >= margin && high_x + margin <= grid.width as i32;
    let fits_y = low_y >= margin && high_y + margin <= grid.height as i32;

    fits_x && fits_y
}

/// The fine blocks at least `margin` px inside the frame, before and after `motion`.
pub(super) fn interior_blocks(grid: &PassGrid, motion: [i32; 2], margin: i32) -> Vec<(u32, u32)> {
    let mut blocks = Vec::new();
    for block_y in 0..grid.blocks_y {
        for block_x in 0..grid.blocks_x {
            if is_interior(grid, block_x, block_y, motion, margin) {
                blocks.push((block_x, block_y));
            }
        }
    }

    blocks
}

fn median(values: &mut [f32]) -> f32 {
    values.sort_unstable_by(f32::total_cmp);

    values[values.len() / 2]
}

pub(super) fn check_recalculation_keeps_good_inherited_vectors(runner: FineRunner) {
    let (width, height) = (256, 192);
    let pan = [3, -2];
    let params = PassParams::default();
    let plates = fbm_frames(width, height, &[(0, 0), (pan[0], pan[1])]);
    let centre_grain = grain(width, height, GRAIN_SIGMA, 0.0, 81);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, 0.0, 82);
    let centre = add(&plates[0], &centre_grain);
    let neighbour = add(&plates[1], &neighbour_grain);
    let camera = translation(pan[0] as f32, pan[1] as f32);
    let case = FineCase {
        centre: &centre,
        neighbour: &neighbour,
        camera: &camera,
        parent: None,
    };

    let run = runner(&case);

    let grid = PassGrid::for_level(width, height, &FINE);
    let interior = interior_blocks(&grid, pan, 16);
    let threshold = run.threshold(&params);
    let host = host_recalculate(&run.centre, &run.neighbour, &run.parent, run.v, run.area, &params);
    assert!(!interior.is_empty());

    let mut searched = 0;
    for (block_x, block_y) in &interior {
        let index = (block_y * grid.blocks_x + block_x) as usize;
        let vector = run.field.at(*block_x as i32, *block_y as i32);
        assert_eq!(vector, pan, "block ({block_x}, {block_y})");

        // The block kept the pan it inherited, so a cost at or below the threshold means no search.
        let cost = run.costs[index];
        let host_searched = host.searched[index];
        if cost > threshold || host_searched {
            searched += 1;
        }
    }

    assert_eq!(
        searched,
        0,
        "{searched} of {} interior blocks searched",
        interior.len()
    );
}

#[test]
fn recalculation_keeps_good_inherited_vectors() {
    check_recalculation_keeps_good_inherited_vectors(fine_on_cubecl);
}

/// The spread of the disc's texture, 25 code values in 8 bits.
const DISC_TEXTURE_SIGMA: f32 = 0.1;

/// The clumping of the disc's texture, so its detail spans a few pixels.
const DISC_TEXTURE_CLUMP: f32 = 1.0;

/// A frame pair of a still fbm plate with a textured disc of `radius` moving by `motion`.
///
/// A pixel is inside the disc when its centre lies within `radius` of the disc's centre in that
/// frame.
fn moving_disc(
    width: u32,
    height: u32,
    disc_centre: (f32, f32),
    radius: f32,
    motion: [i32; 2],
) -> (Plane, Plane) {
    let plate = fbm_frames(width, height, &[(0, 0)]).remove(0);
    let texture = grain(width, height, DISC_TEXTURE_SIGMA, DISC_TEXTURE_CLUMP, 93);

    let mut frames = Vec::with_capacity(2);
    for frame_index in 0..2 {
        let shift_x = motion[0] * frame_index;
        let shift_y = motion[1] * frame_index;
        let mut samples = plate.samples.clone();
        for y in 0..height as i32 {
            for x in 0..width as i32 {
                let distance_x = (x - shift_x) as f32 + 0.5 - disc_centre.0;
                let distance_y = (y - shift_y) as f32 + 0.5 - disc_centre.1;
                let inside = distance_x * distance_x + distance_y * distance_y < radius * radius;
                if inside {
                    let index = (y * width as i32 + x) as usize;
                    let detail = texture.at(x - shift_x, y - shift_y);
                    samples[index] = 0.5 + detail;
                }
            }
        }

        frames.push(Plane::new(width, height, samples));
    }

    let neighbour = frames.pop().expect("two frames");
    let centre = frames.pop().expect("two frames");

    (centre, neighbour)
}

/// Whether every pixel centre of a fine block lies within `radius` of `disc_centre`.
fn block_inside_disc(
    grid: &PassGrid,
    block_x: u32,
    block_y: u32,
    disc_centre: (f32, f32),
    radius: f32,
) -> bool {
    let (origin_x, origin_y) = grid.block_origin(block_x, block_y);
    let block = FINE.block as f32;
    let corners = [
        (origin_x as f32 + 0.5, origin_y as f32 + 0.5),
        (origin_x as f32 + block - 0.5, origin_y as f32 + 0.5),
        (origin_x as f32 + 0.5, origin_y as f32 + block - 0.5),
        (origin_x as f32 + block - 0.5, origin_y as f32 + block - 0.5),
    ];

    corners.iter().all(|(corner_x, corner_y)| {
        let distance_x = corner_x - disc_centre.0;
        let distance_y = corner_y - disc_centre.1;
        distance_x * distance_x + distance_y * distance_y < radius * radius
    })
}

/// A level-3 field reading `vector` on the blocks whose footprint touches the disc and zero
/// elsewhere.
fn field_over_disc(
    width: u32,
    height: u32,
    disc_centre: (f32, f32),
    radius: f32,
    vector: [i32; 2],
) -> VectorField {
    let grid = PassGrid::for_level(width, height, &LEVEL3);
    let block = LEVEL3.block as f32;

    let mut vectors = Vec::with_capacity(grid.blocks() as usize);
    for block_y in 0..grid.blocks_y {
        for block_x in 0..grid.blocks_x {
            let (origin_x, origin_y) = grid.block_origin(block_x, block_y);
            let left = origin_x as f32;
            let top = origin_y as f32;
            let nearest_x = disc_centre.0.clamp(left, left + block);
            let nearest_y = disc_centre.1.clamp(top, top + block);
            let distance_x = nearest_x - disc_centre.0;
            let distance_y = nearest_y - disc_centre.1;
            let touches = distance_x * distance_x + distance_y * distance_y < radius * radius;
            let entry = if touches { vector } else { [0, 0] };
            vectors.push(entry);
        }
    }

    VectorField {
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        vectors,
    }
}

pub(super) fn check_recalculation_fixes_a_small_moving_object(runner: FineRunner) {
    let (width, height) = (256, 192);
    let motion = [3, 0];
    let radius = 6.0;
    let disc_centre = (94.0, 74.0);
    let (plate_centre, plate_neighbour) = moving_disc(width, height, disc_centre, radius, motion);
    let centre_grain = grain(width, height, GRAIN_SIGMA, 0.0, 91);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, 0.0, 92);
    let centre = add(&plate_centre, &centre_grain);
    let neighbour = add(&plate_neighbour, &neighbour_grain);
    let camera = translation(0.0, 0.0);
    let parent = field_over_disc(width, height, disc_centre, radius, [2, 0]);
    let case = FineCase {
        centre: &centre,
        neighbour: &neighbour,
        camera: &camera,
        parent: Some(&parent),
    };

    let run = runner(&case);

    let grid = PassGrid::for_level(width, height, &FINE);
    let params = PassParams::default();
    let host = host_recalculate(&run.centre, &run.neighbour, &run.parent, run.v, run.area, &params);
    assert_eq!(run.field, host.field);

    let mut inside = 0;
    for block_y in 0..grid.blocks_y {
        for block_x in 0..grid.blocks_x {
            if !block_inside_disc(&grid, block_x, block_y, disc_centre, radius) {
                continue;
            }

            let index = (block_y * grid.blocks_x + block_x) as usize;
            let vector = run.field.vectors[index];
            assert!(
                host.searched[index],
                "block ({block_x}, {block_y}) kept its inherited vector"
            );
            assert_eq!(vector, motion, "block ({block_x}, {block_y})");
            inside += 1;
        }
    }

    assert!(inside > 0, "no fine block lies inside the disc");
}

#[test]
fn recalculation_fixes_a_small_moving_object() {
    check_recalculation_fixes_a_small_moving_object(fine_on_cubecl);
}

/// The fractional pan the sub-pixel test recovers.
const FRACTIONAL_PAN: [f32; 2] = [2.4, -1.3];

/// The whole-pixel motion that reaches past [FRACTIONAL_PAN] on both axes.
const FRACTIONAL_PAN_REACH: [i32; 2] = [FRACTIONAL_PAN[0].ceil() as i32, FRACTIONAL_PAN[1].floor() as i32];

pub(super) fn check_subpixel_offset_recovers_a_fractional_pan(runner: FineRunner) {
    let (width, height) = (256, 192);
    let truth = FRACTIONAL_PAN;
    let shifts = [(0.0, 0.0), (f64::from(truth[0]), f64::from(truth[1]))];
    let plates = fbm_frames_at(width, height, &shifts);
    let sigma = 2.0 / 255.0;
    let centre_grain = grain(width, height, sigma, 0.0, 101);
    let neighbour_grain = grain(width, height, sigma, 0.0, 102);
    let centre = add(&plates[0], &centre_grain);
    let neighbour = add(&plates[1], &neighbour_grain);
    let camera = translation(truth[0], truth[1]);
    let case = FineCase {
        centre: &centre,
        neighbour: &neighbour,
        camera: &camera,
        parent: None,
    };

    let run = runner(&case);

    let grid = PassGrid::for_level(width, height, &FINE);
    let interior = interior_blocks(&grid, FRACTIONAL_PAN_REACH, 32);
    let length = truth[0].hypot(truth[1]);
    let mut errors = Vec::with_capacity(interior.len());
    let mut relative = Vec::with_capacity(interior.len());
    for (block_x, block_y) in &interior {
        let index = (block_y * grid.blocks_x + block_x) as usize;
        let vector = run.field.vectors[index];
        let offset = run.offsets[index];
        let found_x = vector[0] as f32 + offset[0];
        let found_y = vector[1] as f32 + offset[1];
        let error = (found_x - truth[0]).hypot(found_y - truth[1]);
        errors.push(error);
        relative.push(error / length);
    }

    let median_error = median(&mut errors);
    let median_relative = median(&mut relative);
    assert!(median_error < 0.05, "median offset error {median_error} px");
    assert!(median_relative < 0.05, "median relative error {median_relative}");
}

#[test]
fn subpixel_offset_recovers_a_fractional_pan() {
    check_subpixel_offset_recovers_a_fractional_pan(fine_on_cubecl);
}

pub(super) fn check_fine_matches_host_reference(runner: FineRunner) {
    let params = PassParams::default();
    let camera: Affine = [1.004, 0.0, 0.0, 1.004, 2.6, -1.4];

    let mut searched = 0;
    for (width, height) in [(9, 9), (37, 23), (200, 136)] {
        let plates = fbm_frames(width, height, &[(0, 0), (3, -2)]);
        let centre_grain = grain(width, height, GRAIN_SIGMA, 0.0, 111);
        let neighbour_grain = grain(width, height, GRAIN_SIGMA, 0.0, 112);
        let centre = add(&plates[0], &centre_grain);
        let neighbour = add(&plates[1], &neighbour_grain);
        let parent = jittered_field(width, height, [3, -2], 113);
        let case = FineCase {
            centre: &centre,
            neighbour: &neighbour,
            camera: &camera,
            parent: Some(&parent),
        };

        let run = runner(&case);

        let size = format!("{width}x{height}");
        let host = host_recalculate(&run.centre, &run.neighbour, &parent, run.v, run.area, &params);
        assert_eq!(run.field, host.field, "{size} vectors");

        searched += host.searched.iter().filter(|searched| **searched).count();

        for (index, (gpu_cost, host_cost)) in run.costs.iter().zip(&host.costs).enumerate() {
            let scale = host_cost.abs().max(1e-6);
            let relative = (gpu_cost - host_cost).abs() / scale;
            assert!(
                relative <= 1e-3,
                "{size} block {index}: gpu cost {gpu_cost} host {host_cost}"
            );
        }

        let host_offsets = host_subpixel(&run.centre, &run.neighbour, &run.field, run.v, &params);
        for (index, (gpu_offset, host_offset)) in run.offsets.iter().zip(&host_offsets).enumerate() {
            let gap_x = (gpu_offset[0] - host_offset[0]).abs();
            let gap_y = (gpu_offset[1] - host_offset[1]).abs();
            assert!(
                gap_x <= 1e-3 && gap_y <= 1e-3,
                "{size} block {index}: gpu offset {gpu_offset:?} host {host_offset:?}"
            );
        }
    }

    assert!(searched > 0, "the recalculation searched no block");
}

#[test]
fn fine_matches_host_reference() {
    check_fine_matches_host_reference(fine_on_cubecl);
}
