use cubecl::prelude::*;
use cubecl::server::Handle;

use super::fixtures::{GRAIN_SIGMA, PairStats, add, fbm_frames, flat_plate, grain, grain_stats};
use super::reference::{
    Affine,
    HostStarts,
    IDENTITY,
    Plane,
    VectorField,
    host_blur,
    host_downsample,
    host_level_search,
    translation,
};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::{LevelGuide, coarse_dims, run_downsample};
use crate::motion::pass::params::{COARSE, COARSE_SCALE, LEVELS, LevelSpec, PassParams};
use crate::motion::pass::search::{LevelInputs, LevelOutputs, LevelStarts, run_level_search};
use crate::testing::test_client;

/// One level's guides and results from the GPU.
pub(super) struct LevelRun {
    /// The level searched.
    pub level: LevelSpec,
    /// The centre frame's guide for the level.
    pub centre: Plane,
    /// The neighbour frame's guide for the level.
    pub neighbour: Plane,
    /// The coarse field on level 1, the coarser level's field below it, and `None` on the coarse
    /// level.
    pub parent: Option<VectorField>,
    /// Each block's winning vector.
    pub field: VectorField,
    /// Each block's winning SSD.
    pub costs: Vec<f32>,
}

/// A frame pair with the camera and grain stats every level search reads.
pub(super) struct LevelsCase<'a> {
    /// The centre frame.
    pub centre: &'a Plane,
    /// The neighbour frame.
    pub neighbour: &'a Plane,
    /// The camera model, which the levels read as the model after [JUNK_CAMERA].
    pub camera: &'a Affine,
    /// The grain variance the levels read as `quick_v`.
    pub v: f32,
    /// The grain area the levels read as `quick_area`.
    pub area: f32,
}

/// Runs the coarse level and levels 1 to 3 of a frame pair on the GPU, each level seeded by the
/// one before.
pub(super) type LevelsRunner = fn(&LevelsCase) -> Vec<LevelRun>;

impl LevelRun {
    fn host_starts(&self, index: usize) -> HostStarts<'_> {
        match (&self.parent, index) {
            (None, _) => HostStarts::Coarse,
            (Some(coarse), 0) => HostStarts::Camera {
                seeds: None,
                coarse: Some(coarse),
            },
            (Some(parent), _) => HostStarts::Parent(parent),
        }
    }
}

pub(super) fn upload(client: &Client, samples: &[f32]) -> Handle {
    let bytes = f32::as_bytes(samples);
    client.create_from_slice(bytes)
}

pub(super) fn read_f32(client: &Client, handle: &Handle) -> Vec<f32> {
    let bytes = client.read_one(handle.clone()).expect("readback failed");
    f32::from_bytes(&bytes).to_vec()
}

pub(super) fn read_i32(client: &Client, handle: &Handle) -> Vec<i32> {
    let bytes = client.read_one(handle.clone()).expect("readback failed");
    i32::from_bytes(&bytes).to_vec()
}

/// A model the search must never read, so a wrong camera index shows.
pub(super) const JUNK_CAMERA: Affine = [0.5, 0.3, -0.2, 1.7, 40.0, -33.0];

/// A slight zoom with a sub-pixel pan, the camera of the host and parity comparisons.
pub(super) const ZOOM_PAN_CAMERA: Affine = [1.004, 0.0, 0.0, 1.004, 2.6, -1.4];

/// How far the stats' full `v` and `area` sit from the quick ones, so reading the wrong words shows.
const FULL_STATS_FACTOR: f32 = 10.0;

/// The pair stats words, with `v` and `area` as the quick values the levels read.
pub(super) fn stats_words(v: f32, area: f32) -> Vec<u32> {
    let stats = PairStats {
        quick_v: v,
        quick_area: area,
        v: v * FULL_STATS_FACTOR,
        area: area * FULL_STATS_FACTOR,
        cut: 0,
    };

    vec![
        stats.quick_v.to_bits(),
        stats.quick_area.to_bits(),
        stats.v.to_bits(),
        stats.area.to_bits(),
        stats.cut,
    ]
}

/// Builds the level's guide of a plane on the GPU.
pub(super) fn gpu_guide(
    client: &Client,
    plane: &Handle,
    width: u32,
    height: u32,
    level: &LevelSpec,
) -> (Handle, Plane) {
    let guide = LevelGuide::new(client, level);
    let plane_len = (width * height) as usize;
    let scratch = client.empty(plane_len * size_of::<f32>());
    let output = client.empty(plane_len * size_of::<f32>());
    guide.run(client, plane, width, height, &scratch, &output);

    let samples = read_f32(client, &output);
    let samples = samples[..plane_len].to_vec();
    let plane = Plane::new(width, height, samples);

    (output, plane)
}

/// The GPU inputs every level of [run_levels] shares.
struct SharedInputs {
    camera: Handle,
    stats: Handle,
    unused: Handle,
}

/// The level-1 guide averaged down to the coarse guide on the GPU.
fn gpu_coarse_guide(client: &Client, first_guide: &Handle, width: u32, height: u32) -> (Handle, Plane) {
    let (coarse_width, coarse_height) = coarse_dims(width, height);
    let coarse_len = (coarse_width * coarse_height) as usize;
    let coarse = client.empty(coarse_len * size_of::<f32>());
    run_downsample(client, first_guide, width, height, &coarse);

    let samples = read_f32(client, &coarse);
    let samples = samples[..coarse_len].to_vec();
    let plane = Plane::new(coarse_width, coarse_height, samples);

    (coarse, plane)
}

/// Runs one level search on the GPU and reads back its field and costs.
fn run_one_level(
    client: &Client,
    level: &LevelSpec,
    guides: (&Handle, &Handle),
    starts: LevelStarts,
    shared: &SharedInputs,
    size: (u32, u32),
) -> (Handle, VectorField, Vec<f32>) {
    let grid = PassGrid::for_level(size.0, size.1, level);
    let blocks = grid.blocks() as usize;
    let vectors = client.empty(blocks * 2 * size_of::<i32>());
    let costs = client.empty(blocks * size_of::<f32>());

    let inputs = LevelInputs {
        centre: guides.0,
        neighbour: guides.1,
        starts,
        unused: &shared.unused,
        camera: &shared.camera,
        camera_index: 1,
        guide_stats: &shared.stats,
        width: size.0,
        height: size.1,
        params: PassParams::default(),
    };
    let outputs = LevelOutputs {
        vectors: &vectors,
        costs: &costs,
    };
    run_level_search(client, level, &inputs, &outputs).expect("level search failed");

    let words = read_i32(client, &vectors);
    let field = VectorField::from_words(grid.blocks_x, grid.blocks_y, &words);
    let cost_values = read_f32(client, &costs);
    let costs = cost_values[..blocks].to_vec();

    (vectors, field, costs)
}

/// Runs the coarse level and levels 1 to 3 on CubeCL, each level seeded by the one before.
///
/// The coarse level comes first. The case's camera is the second model of the uploaded buffer,
/// after [JUNK_CAMERA].
fn levels_on_cubecl(case: &LevelsCase) -> Vec<LevelRun> {
    let client = test_client();

    run_levels(&client, case)
}

fn run_levels(client: &Client, case: &LevelsCase) -> Vec<LevelRun> {
    let width = case.centre.width;
    let height = case.centre.height;
    let centre_handle = upload(client, &case.centre.samples);
    let neighbour_handle = upload(client, &case.neighbour.samples);
    let mut models = JUNK_CAMERA.to_vec();
    models.extend_from_slice(case.camera);
    let words = stats_words(case.v, case.area);
    let stats_bytes = u32::as_bytes(&words);
    let camera_handle = upload(client, &models);
    let stats_handle = client.create_from_slice(stats_bytes);
    let unused = client.empty(size_of::<i32>());
    let shared = SharedInputs {
        camera: camera_handle,
        stats: stats_handle,
        unused,
    };

    let mut guides = Vec::with_capacity(LEVELS.len());
    for level in &LEVELS {
        let centre_guide = gpu_guide(client, &centre_handle, width, height, level);
        let neighbour_guide = gpu_guide(client, &neighbour_handle, width, height, level);
        guides.push((centre_guide, neighbour_guide));
    }

    let (first_centre, first_neighbour) = &guides[0];
    let (centre_coarse, centre_coarse_plane) = gpu_coarse_guide(client, &first_centre.0, width, height);
    let (neighbour_coarse, neighbour_coarse_plane) =
        gpu_coarse_guide(client, &first_neighbour.0, width, height);
    let coarse_size = coarse_dims(width, height);
    let coarse_guides = (&centre_coarse, &neighbour_coarse);
    let (coarse_vectors, coarse_field, coarse_costs) = run_one_level(
        client,
        &COARSE,
        coarse_guides,
        LevelStarts::Coarse,
        &shared,
        coarse_size,
    );

    let mut runs = vec![LevelRun {
        level: COARSE,
        centre: centre_coarse_plane,
        neighbour: neighbour_coarse_plane,
        parent: None,
        field: coarse_field,
        costs: coarse_costs,
    }];
    let mut parent_handle = coarse_vectors;
    for (index, (level, (centre_guide, neighbour_guide))) in LEVELS.iter().zip(guides).enumerate() {
        let starts = if index == 0 {
            LevelStarts::Camera {
                seeds: None,
                coarse: Some(&parent_handle),
            }
        } else {
            LevelStarts::Parent(&parent_handle)
        };
        let level_guides = (&centre_guide.0, &neighbour_guide.0);
        let (vectors, field, costs) =
            run_one_level(client, level, level_guides, starts, &shared, (width, height));
        let parent = runs.last().map(|run| run.field.clone());

        runs.push(LevelRun {
            level: *level,
            centre: centre_guide.1,
            neighbour: neighbour_guide.1,
            parent,
            field,
            costs,
        });
        parent_handle = vectors;
    }

    runs
}

/// Whether a block and the reach of its search stay at least 16 px inside the frame.
fn is_interior(grid: &PassGrid, level: &LevelSpec, block_x: u32, block_y: u32) -> bool {
    let margin = 16;
    let (origin_x, origin_y) = grid.block_origin(block_x, block_y);
    let block = level.block as i32;
    let fits_x = origin_x >= margin && origin_x + block + margin <= grid.width as i32;
    let fits_y = origin_y >= margin && origin_y + block + margin <= grid.height as i32;

    fits_x && fits_y
}

pub(super) fn check_whole_pixel_pan_is_found_at_every_level(runner: LevelsRunner) {
    let (width, height) = (256, 192);
    let truth = [5, -3];
    let plates = fbm_frames(width, height, &[(0, 0), (truth[0], truth[1])]);
    let centre_grain = grain(width, height, GRAIN_SIGMA, 0.0, 11);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, 0.0, 12);
    let centre = add(&plates[0], &centre_grain);
    let neighbour = add(&plates[1], &neighbour_grain);
    let (v, area) = grain_stats(&centre_grain);
    let case = LevelsCase {
        centre: &centre,
        neighbour: &neighbour,
        camera: &IDENTITY,
        v,
        area,
    };

    let runs = runner(&case);

    // The coarse level reads the pan in coarse pixels, which do not divide it.
    for run in &runs[1..] {
        let grid = PassGrid::for_level(width, height, &run.level);
        let mut checked = 0;
        for block_y in 0..grid.blocks_y {
            for block_x in 0..grid.blocks_x {
                if !is_interior(&grid, &run.level, block_x, block_y) {
                    continue;
                }

                let vector = run.field.at(block_x as i32, block_y as i32);
                assert_eq!(
                    vector, truth,
                    "level {} block ({block_x}, {block_y})",
                    run.level.block,
                );
                checked += 1;
            }
        }

        assert!(checked > 0, "level {} has no interior block", run.level.block);
    }
}

#[test]
fn whole_pixel_pan_is_found_at_every_level() {
    check_whole_pixel_pan_is_found_at_every_level(levels_on_cubecl);
}

/// Builds the guide of `level` from a frame plane on the GPU.
pub(super) type GuideRunner = fn(&Plane, &LevelSpec) -> Plane;

/// Builds the level-1 guide of a frame plane on the GPU, then the coarse guide from it.
pub(super) type CoarseGuideRunner = fn(&Plane) -> CoarseGuides;

/// The level-1 guide of a frame and the coarse guide averaged down from it.
pub(super) struct CoarseGuides {
    /// The level-1 guide.
    pub first: Plane,
    /// The coarse guide.
    pub coarse: Plane,
}

pub(super) fn check_guides_match_host_reference(run: GuideRunner) {
    for (width, height) in [(37, 23), (200, 136)] {
        let plates = fbm_frames(width, height, &[(0, 0)]);
        let plate_grain = grain(width, height, GRAIN_SIGMA, 0.0, 3);
        let frame = add(&plates[0], &plate_grain);

        for level in &LEVELS {
            let gpu = run(&frame, level);
            let host = host_blur(&frame, level.blur);
            assert_eq!((gpu.width, gpu.height), (host.width, host.height));

            for (index, (gpu_value, host_value)) in gpu.samples.iter().zip(&host.samples).enumerate() {
                let gap = (gpu_value - host_value).abs();
                assert!(
                    gap <= 1e-6,
                    "{width}x{height} level {} sample {index}: gpu {gpu_value} host {host_value}",
                    level.block,
                );
            }
        }
    }
}

fn guide_on_cubecl(frame: &Plane, level: &LevelSpec) -> Plane {
    let client = test_client();
    let handle = upload(&client, &frame.samples);
    let (_, plane) = gpu_guide(&client, &handle, frame.width, frame.height, level);

    plane
}

#[test]
fn guides_match_host_reference() {
    check_guides_match_host_reference(guide_on_cubecl);
}

pub(super) fn check_coarse_guide_matches_host_reference(run: CoarseGuideRunner) {
    for (width, height) in [(37, 23), (200, 136)] {
        let plates = fbm_frames(width, height, &[(0, 0)]);
        let plate_grain = grain(width, height, GRAIN_SIGMA, 0.0, 5);
        let frame = add(&plates[0], &plate_grain);

        let guides = run(&frame);
        let gpu = guides.coarse;
        let host = host_downsample(&guides.first);
        assert_eq!((gpu.width, gpu.height), coarse_dims(width, height));
        assert_eq!((gpu.width, gpu.height), (host.width, host.height));

        for (index, (gpu_value, host_value)) in gpu.samples.iter().zip(&host.samples).enumerate() {
            let gap = (gpu_value - host_value).abs();
            assert!(
                gap <= 1e-6,
                "{width}x{height} sample {index}: gpu {gpu_value} host {host_value}"
            );
        }
    }
}

fn coarse_guide_on_cubecl(frame: &Plane) -> CoarseGuides {
    let client = test_client();
    let handle = upload(&client, &frame.samples);
    let (first_guide, first) = gpu_guide(&client, &handle, frame.width, frame.height, &LEVELS[0]);
    let (_, coarse) = gpu_coarse_guide(&client, &first_guide, frame.width, frame.height);

    CoarseGuides { first, coarse }
}

#[test]
fn coarse_guide_matches_host_reference() {
    check_coarse_guide_matches_host_reference(coarse_guide_on_cubecl);
}

/// The frame shape the host reference checks run on.
pub(super) const ON_THE_COARSE_GRID: (u32, u32) = (200, 136);

/// A frame shape whose sides the coarse grid does not divide.
pub(super) const OFF_THE_COARSE_GRID: (u32, u32) = (202, 138);

/// Runs every level of a fBm pair shifted by (3, -2) on the GPU and checks each against the host
/// reference.
pub(super) fn check_levels_match_host(runner: LevelsRunner, size: (u32, u32)) {
    let (width, height) = size;
    let plates = fbm_frames(width, height, &[(0, 0), (3, -2)]);
    let centre_grain = grain(width, height, GRAIN_SIGMA, 0.0, 21);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, 0.0, 22);
    let centre = add(&plates[0], &centre_grain);
    let neighbour = add(&plates[1], &neighbour_grain);
    let (v, area) = grain_stats(&centre_grain);
    let params = PassParams::default();
    let case = LevelsCase {
        centre: &centre,
        neighbour: &neighbour,
        camera: &ZOOM_PAN_CAMERA,
        v,
        area,
    };

    let runs = runner(&case);

    for (index, run) in runs.iter().enumerate() {
        let level_index = index.saturating_sub(1);
        let (field, costs) = host_level_search(
            &run.centre,
            &run.neighbour,
            run.host_starts(level_index),
            &ZOOM_PAN_CAMERA,
            v,
            area,
            &run.level,
            &params,
        );

        assert_eq!(run.field, field, "level {} vectors", run.level.block);

        for (index, (gpu_cost, host_cost)) in run.costs.iter().zip(&costs).enumerate() {
            let scale = host_cost.abs().max(1e-6);
            let relative = (gpu_cost - host_cost).abs() / scale;
            assert!(
                relative <= 1e-3,
                "level {} block {index}: gpu {gpu_cost} host {host_cost}",
                run.level.block,
            );
        }
    }
}

#[test]
fn kernel_matches_host_reference() {
    check_levels_match_host(levels_on_cubecl, ON_THE_COARSE_GRID);
}

#[test]
fn kernel_matches_host_reference_off_the_coarse_grid() {
    check_levels_match_host(levels_on_cubecl, OFF_THE_COARSE_GRID);
}

pub(super) fn check_whole_coarse_pixel_pan_is_found_by_the_coarse_level(runner: LevelsRunner) {
    let (width, height) = (512, 384);
    let truth = [8, -4];
    let plates = fbm_frames(width, height, &[(0, 0), (truth[0], truth[1])]);
    let centre_grain = grain(width, height, GRAIN_SIGMA, 0.0, 31);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, 0.0, 32);
    let centre = add(&plates[0], &centre_grain);
    let neighbour = add(&plates[1], &neighbour_grain);
    let (v, area) = grain_stats(&centre_grain);
    let case = LevelsCase {
        centre: &centre,
        neighbour: &neighbour,
        camera: &IDENTITY,
        v,
        area,
    };

    let runs = runner(&case);

    let coarse = &runs[0];
    let scale = COARSE_SCALE as i32;
    let coarse_truth = [truth[0] / scale, truth[1] / scale];
    let grid = PassGrid::for_level(coarse.centre.width, coarse.centre.height, &COARSE);
    let mut checked = 0;
    for block_y in 0..grid.blocks_y {
        for block_x in 0..grid.blocks_x {
            if !is_interior(&grid, &COARSE, block_x, block_y) {
                continue;
            }

            let vector = coarse.field.at(block_x as i32, block_y as i32);
            assert_eq!(vector, coarse_truth, "coarse block ({block_x}, {block_y})");
            checked += 1;
        }
    }

    assert!(checked > 0, "the coarse level has no interior block");
}

#[test]
fn whole_coarse_pixel_pan_is_found_by_the_coarse_level() {
    check_whole_coarse_pixel_pan_is_found_by_the_coarse_level(levels_on_cubecl);
}

pub(super) fn check_clumped_flat_does_not_lock_to_grain(runner: LevelsRunner) {
    let (width, height) = (256, 256);
    let truth = [2, 0];
    let plate = flat_plate(width, height);
    let centre_grain = grain(width, height, GRAIN_SIGMA, 2.0, 31);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, 2.0, 32);
    let centre = add(&plate, &centre_grain);
    let neighbour = add(&plate, &neighbour_grain);
    let (v, area) = grain_stats(&centre_grain);
    let camera = translation(truth[0] as f32, truth[1] as f32);
    let case = LevelsCase {
        centre: &centre,
        neighbour: &neighbour,
        camera: &camera,
        v,
        area,
    };

    let runs = runner(&case);

    let finest = runs.last().expect("three levels ran");
    let total = finest.field.vectors.len();
    let correct = finest
        .field
        .vectors
        .iter()
        .filter(|vector| **vector == truth)
        .count();
    let share = correct as f32 / total as f32;
    assert!(
        share >= 0.9,
        "{correct} of {total} level-3 vectors read {truth:?}"
    );
}

#[test]
fn clumped_flat_does_not_lock_to_grain() {
    check_clumped_flat_does_not_lock_to_grain(levels_on_cubecl);
}

/// A frame smaller than one coarse block, with odd sides.
pub(super) const TINY_ODD_FRAME: (u32, u32) = (37, 23);

pub(super) fn check_levels_on_a_tiny_odd_frame(runner: LevelsRunner) {
    let (width, height) = TINY_ODD_FRAME;
    let plates = fbm_frames(width, height, &[(0, 0), (1, 1)]);
    let centre_grain = grain(width, height, GRAIN_SIGMA, 0.0, 41);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, 0.0, 42);
    let centre = add(&plates[0], &centre_grain);
    let neighbour = add(&plates[1], &neighbour_grain);
    let (v, area) = grain_stats(&centre_grain);
    let case = LevelsCase {
        centre: &centre,
        neighbour: &neighbour,
        camera: &IDENTITY,
        v,
        area,
    };

    let runs = runner(&case);

    // The coarse field is in coarse pixels, so level 1 reaches the scaled coarse reach plus its own.
    let mut reach = 0;
    let mut scale = COARSE_SCALE as i32;
    for run in &runs {
        let grid = PassGrid::for_level(run.centre.width, run.centre.height, &run.level);
        assert_eq!(run.field.blocks_x, grid.blocks_x);
        assert_eq!(run.field.blocks_y, grid.blocks_y);
        assert_eq!(run.costs.len() as u64, grid.blocks());

        reach = reach * scale + run.level.radius as i32;
        scale = 1;
        for vector in &run.field.vectors {
            let inside = vector[0].abs() <= reach && vector[1].abs() <= reach;
            assert!(inside, "level {} read {vector:?} past {reach}", run.level.block);
        }

        for cost in &run.costs {
            assert!(cost.is_finite());
        }
    }
}

#[test]
fn levels_on_a_tiny_odd_frame() {
    check_levels_on_a_tiny_odd_frame(levels_on_cubecl);
}
