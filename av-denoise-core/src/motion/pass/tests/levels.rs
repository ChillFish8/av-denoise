use cubecl::prelude::*;
use cubecl::server::Handle;

use super::fixtures::{GRAIN_SIGMA, add, fbm_frames, flat_plate, grain, grain_stats};
use super::reference::{Affine, IDENTITY, Plane, VectorField, host_blur, host_level_search, translation};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::guide::LevelGuide;
use crate::motion::pass::params::{LEVELS, LevelSpec, PassParams};
use crate::motion::pass::ring::PairStats;
use crate::motion::pass::search::{LevelInputs, LevelOutputs, run_level_search};
use crate::testing::test_client;

/// One level's guides and results from the GPU.
struct LevelRun {
    level: LevelSpec,
    centre: Plane,
    neighbour: Plane,
    parent: Option<VectorField>,
    field: VectorField,
    costs: Vec<f32>,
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

/// How far the stats' full `v` and `area` sit from the quick ones, so reading the wrong words shows.
const FULL_STATS_FACTOR: f32 = 10.0;

/// The pair stats words, with `v` and `area` as the quick values the levels read.
fn stats_words(v: f32, area: f32) -> Vec<u32> {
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

/// Runs levels 1 to 3 on the GPU, each level seeded by the one before.
///
/// `camera` is the second model of the uploaded buffer, after [JUNK_CAMERA].
fn run_levels(
    client: &Client,
    centre: &Plane,
    neighbour: &Plane,
    camera: &Affine,
    v: f32,
    area: f32,
) -> Vec<LevelRun> {
    let width = centre.width;
    let height = centre.height;
    let params = PassParams::default();
    let centre_handle = upload(client, &centre.samples);
    let neighbour_handle = upload(client, &neighbour.samples);
    let mut models = JUNK_CAMERA.to_vec();
    models.extend_from_slice(camera);
    let camera_handle = upload(client, &models);
    let words = stats_words(v, area);
    let stats_bytes = u32::as_bytes(&words);
    let stats_handle = client.create_from_slice(stats_bytes);

    let unused = client.empty(size_of::<i32>());

    let mut runs: Vec<LevelRun> = Vec::new();
    let mut parent_handle: Option<Handle> = None;
    for level in &LEVELS {
        let (centre_guide, centre_plane) = gpu_guide(client, &centre_handle, width, height, level);
        let (neighbour_guide, neighbour_plane) = gpu_guide(client, &neighbour_handle, width, height, level);

        let grid = PassGrid::for_level(width, height, level);
        let blocks = grid.blocks() as usize;
        let vectors = client.empty(blocks * 2 * size_of::<i32>());
        let costs = client.empty(blocks * size_of::<f32>());

        let inputs = LevelInputs {
            centre: &centre_guide,
            neighbour: &neighbour_guide,
            parent: parent_handle.as_ref(),
            seeds: None,
            unused: &unused,
            camera: &camera_handle,
            camera_index: 1,
            guide_stats: &stats_handle,
            width,
            height,
            params,
        };
        let outputs = LevelOutputs {
            vectors: &vectors,
            costs: &costs,
        };
        run_level_search(client, level, &inputs, &outputs).expect("level search failed");

        let words = read_i32(client, &vectors);
        let field = VectorField::from_words(grid.blocks_x, grid.blocks_y, &words);
        let cost_values = read_f32(client, &costs);
        let parent = runs.last().map(|run| run.field.clone());

        runs.push(LevelRun {
            level: *level,
            centre: centre_plane,
            neighbour: neighbour_plane,
            parent,
            field,
            costs: cost_values[..blocks].to_vec(),
        });
        parent_handle = Some(vectors);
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

#[test]
fn whole_pixel_pan_is_found_at_every_level() {
    let client = test_client();
    let (width, height) = (256, 192);
    let truth = [5, -3];
    let plates = fbm_frames(width, height, &[(0, 0), (truth[0], truth[1])]);
    let centre_grain = grain(width, height, GRAIN_SIGMA, 0.0, 11);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, 0.0, 12);
    let centre = add(&plates[0], &centre_grain);
    let neighbour = add(&plates[1], &neighbour_grain);
    let (v, area) = grain_stats(&centre_grain);

    let runs = run_levels(&client, &centre, &neighbour, &IDENTITY, v, area);

    for run in &runs {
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
fn guides_match_host_reference() {
    let client = test_client();
    for (width, height) in [(37, 23), (200, 136)] {
        let plates = fbm_frames(width, height, &[(0, 0)]);
        let plate_grain = grain(width, height, GRAIN_SIGMA, 0.0, 3);
        let frame = add(&plates[0], &plate_grain);
        let handle = upload(&client, &frame.samples);

        for level in &LEVELS {
            let (_, gpu) = gpu_guide(&client, &handle, width, height, level);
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

#[test]
fn kernel_matches_host_reference() {
    let client = test_client();
    let (width, height) = (200, 136);
    let plates = fbm_frames(width, height, &[(0, 0), (3, -2)]);
    let centre_grain = grain(width, height, GRAIN_SIGMA, 0.0, 21);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, 0.0, 22);
    let centre = add(&plates[0], &centre_grain);
    let neighbour = add(&plates[1], &neighbour_grain);
    let (v, area) = grain_stats(&centre_grain);
    let camera: Affine = [1.004, 0.0, 0.0, 1.004, 2.6, -1.4];
    let params = PassParams::default();

    let runs = run_levels(&client, &centre, &neighbour, &camera, v, area);

    for run in &runs {
        let (field, costs) = host_level_search(
            &run.centre,
            &run.neighbour,
            run.parent.as_ref(),
            None,
            &camera,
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
fn clumped_flat_does_not_lock_to_grain() {
    let client = test_client();
    let (width, height) = (256, 256);
    let truth = [2, 0];
    let plate = flat_plate(width, height);
    let centre_grain = grain(width, height, GRAIN_SIGMA, 2.0, 31);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, 2.0, 32);
    let centre = add(&plate, &centre_grain);
    let neighbour = add(&plate, &neighbour_grain);
    let (v, area) = grain_stats(&centre_grain);
    let camera = translation(truth[0] as f32, truth[1] as f32);

    let runs = run_levels(&client, &centre, &neighbour, &camera, v, area);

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
fn levels_on_a_tiny_odd_frame() {
    let client = test_client();
    let (width, height) = (37, 23);
    let plates = fbm_frames(width, height, &[(0, 0), (1, 1)]);
    let centre_grain = grain(width, height, GRAIN_SIGMA, 0.0, 41);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, 0.0, 42);
    let centre = add(&plates[0], &centre_grain);
    let neighbour = add(&plates[1], &neighbour_grain);
    let (v, area) = grain_stats(&centre_grain);

    let runs = run_levels(&client, &centre, &neighbour, &IDENTITY, v, area);

    let mut reach = 0;
    for run in &runs {
        let grid = PassGrid::for_level(width, height, &run.level);
        assert_eq!(run.field.blocks_x, grid.blocks_x);
        assert_eq!(run.field.blocks_y, grid.blocks_y);
        assert_eq!(run.costs.len() as u64, grid.blocks());

        reach += run.level.radius as i32;
        for vector in &run.field.vectors {
            let inside = vector[0].abs() <= reach && vector[1].abs() <= reach;
            assert!(inside, "level {} read {vector:?} past {reach}", run.level.block);
        }

        for cost in &run.costs {
            assert!(cost.is_finite());
        }
    }
}
