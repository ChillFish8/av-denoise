use cubecl::prelude::*;

use super::fixtures::{GRAIN_SIGMA, add, fbm_frames, grain, grain_stats};
use super::levels::{JUNK_CAMERA, gpu_guide, read_f32, upload};
use super::reference::{
    Affine,
    IDENTITY,
    Plane,
    VectorField,
    host_level3_stats,
    host_quick_noise,
    translation,
};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{LEVELS, PassParams};
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::motion::pass::stats::{
    Level3Inputs,
    QuickInputs,
    StatsScratch,
    run_level3_stats,
    run_quick_noise,
};
use crate::testing::test_client;
use crate::tune::tests::fixtures::hashed_unit;

/// A value no stats word holds, so a word the kernels must not write shows.
pub(super) const SENTINEL: f32 = -7.25;

/// The model index of the camera a stats run reads, after [JUNK_CAMERA].
pub(super) const CAMERA_INDEX: u32 = 1;

/// Runs the quick estimate then the level-3 measurement of a frame pair on the GPU.
///
/// The camera sits at [CAMERA_INDEX] of the uploaded models and the field holds the level-3
/// vectors.
pub(super) type StatsRunner = fn(&Plane, &Plane, &Affine, &VectorField) -> StatsRun;

/// The stats words after each GPU measurement, and the blur 1.0 guides they read.
pub(super) struct StatsRun {
    /// The stats words after the quick estimate.
    pub quick_words: Vec<f32>,
    /// The stats words after the level-3 measurement.
    pub level3_words: Vec<f32>,
    /// The centre frame's blur 1.0 guide.
    pub centre: Plane,
    /// The neighbour frame's blur 1.0 guide.
    pub neighbour: Plane,
}

/// The camera models a stats run uploads, [JUNK_CAMERA] then `camera`.
pub(super) fn camera_models(camera: &Affine) -> Vec<f32> {
    let mut models = JUNK_CAMERA.to_vec();
    models.extend_from_slice(camera);

    models
}

/// Runs the quick estimate then the level-3 measurement on one stats buffer, on CubeCL.
fn stats_on_cubecl(centre: &Plane, neighbour: &Plane, camera: &Affine, field: &VectorField) -> StatsRun {
    let client = test_client();
    let width = centre.width;
    let height = centre.height;
    let level = &LEVELS[LEVELS.len() - 1];
    let centre_plane = upload(&client, &centre.samples);
    let neighbour_plane = upload(&client, &neighbour.samples);
    let (centre_guide, centre_samples) = gpu_guide(&client, &centre_plane, width, height, level);
    let (neighbour_guide, neighbour_samples) = gpu_guide(&client, &neighbour_plane, width, height, level);

    let models = camera_models(camera);
    let camera_handle = upload(&client, &models);
    let sentinels = vec![SENTINEL; PAIR_STATS_WORDS as usize];
    let stats = upload(&client, &sentinels);
    let scratch = StatsScratch::new(&client, width, height);

    let quick = QuickInputs {
        centre: &centre_guide,
        neighbour: &neighbour_guide,
        camera: &camera_handle,
        camera_index: CAMERA_INDEX,
        width,
        height,
        quantile: PassParams::default().guide_quantile,
    };
    run_quick_noise(&client, &quick, &scratch, &stats).expect("quick noise failed");
    let quick_words = read_f32(&client, &stats);

    let words: Vec<i32> = field.vectors.iter().flatten().copied().collect();
    let vector_bytes = i32::as_bytes(&words);
    let vectors = client.create_from_slice(vector_bytes);
    let level3 = Level3Inputs {
        vectors: &vectors,
        centre: &centre_guide,
        neighbour: &neighbour_guide,
        width,
        height,
    };
    run_level3_stats(&client, &level3, &scratch, &stats).expect("level-3 stats failed");
    let level3_words = read_f32(&client, &stats);

    StatsRun {
        quick_words,
        level3_words,
        centre: centre_samples,
        neighbour: neighbour_samples,
    }
}

/// The same vector on every block of the level-3 grid.
pub(super) fn uniform_field(width: u32, height: u32, vector: [i32; 2]) -> VectorField {
    let level = &LEVELS[LEVELS.len() - 1];
    let grid = PassGrid::for_level(width, height, level);
    let vectors = vec![vector; grid.blocks() as usize];

    VectorField {
        blocks_x: grid.blocks_x,
        blocks_y: grid.blocks_y,
        vectors,
    }
}

/// The level-3 grid's vectors, each `vector` moved by up to 2 px per axis.
pub(super) fn jittered_field(width: u32, height: u32, vector: [i32; 2], seed: u32) -> VectorField {
    let mut field = uniform_field(width, height, vector);
    for (index, entry) in field.vectors.iter_mut().enumerate() {
        let draw_x = hashed_unit(2 * index as u32, seed);
        let draw_y = hashed_unit(2 * index as u32 + 1, seed);
        let jitter_x = (draw_x * 5.0).floor() as i32 - 2;
        let jitter_y = (draw_y * 5.0).floor() as i32 - 2;
        entry[0] += jitter_x;
        entry[1] += jitter_y;
    }

    field
}

/// A panned fbm pair with fresh grain of `clump` on each frame, and the centre grain's stats.
fn panned_pair(width: u32, height: u32, pan: [i32; 2], clump: f32) -> (Plane, Plane, (f32, f32)) {
    let plates = fbm_frames(width, height, &[(0, 0), (pan[0], pan[1])]);
    let centre_grain = grain(width, height, GRAIN_SIGMA, clump, 51);
    let neighbour_grain = grain(width, height, GRAIN_SIGMA, clump, 52);
    let centre = add(&plates[0], &centre_grain);
    let neighbour = add(&plates[1], &neighbour_grain);
    let truth = grain_stats(&centre_grain);

    (centre, neighbour, truth)
}

fn assert_close(size: &str, label: &str, gpu: f32, host: f32) {
    let scale = host.abs().max(1e-12);
    let relative = (gpu - host).abs() / scale;
    assert!(relative <= 1e-3, "{size} {label}: gpu {gpu} host {host}");
}

pub(super) fn check_quick_noise_reads_white_grain_near_its_variance(run: StatsRunner) {
    let (width, height) = (256, 192);
    let pan = [3, 1];
    let (centre, neighbour, (truth_v, _)) = panned_pair(width, height, pan, 0.0);
    let camera = translation(pan[0] as f32, pan[1] as f32);
    let field = uniform_field(width, height, pan);

    let stats = run(&centre, &neighbour, &camera, &field);

    let quick_v = stats.quick_words[0];
    let ratio = quick_v / truth_v;
    assert!(
        (0.85..=1.15).contains(&ratio),
        "quick v {quick_v} against blurred grain variance {truth_v} (ratio {ratio})"
    );
}

#[test]
fn quick_noise_reads_white_grain_near_its_variance() {
    check_quick_noise_reads_white_grain_near_its_variance(stats_on_cubecl);
}

/// The blur 1.0 guide correlates white grain, so it reads an area near 60 rather than 1.
pub(super) fn check_area_grows_with_grain_clumping(run: StatsRunner) {
    let (width, height) = (256, 192);
    let pan = [3, 1];
    let camera = translation(pan[0] as f32, pan[1] as f32);
    let field = uniform_field(width, height, pan);

    let (white_centre, white_neighbour, _) = panned_pair(width, height, pan, 0.0);
    let white = run(&white_centre, &white_neighbour, &camera, &field);
    let (clumped_centre, clumped_neighbour, _) = panned_pair(width, height, pan, 2.0);
    let clumped = run(&clumped_centre, &clumped_neighbour, &camera, &field);

    let white_quick = white.quick_words[1];
    let white_level3 = white.level3_words[3];
    assert!(
        (15.0..=80.0).contains(&white_quick),
        "white quick area {white_quick}"
    );
    assert!(
        (15.0..=80.0).contains(&white_level3),
        "white level-3 area {white_level3}"
    );

    let clumped_quick = clumped.quick_words[1];
    let clumped_level3 = clumped.level3_words[3];
    assert!(
        clumped_quick >= 3.0 * white_quick,
        "clumped quick area {clumped_quick} against white {white_quick}"
    );
    assert!(
        clumped_level3 >= 3.0 * white_level3,
        "clumped level-3 area {clumped_level3} against white {white_level3}"
    );
}

#[test]
fn area_grows_with_grain_clumping() {
    check_area_grows_with_grain_clumping(stats_on_cubecl);
}

pub(super) fn check_stats_match_host_reference(run: StatsRunner) {
    let camera: Affine = [1.004, 0.0, 0.0, 1.004, 2.6, -1.4];
    let quantile = PassParams::default().guide_quantile;

    // On 9x9 and 12x10 no block stays inside after the camera's motion, so every block counts.
    for (width, height) in [(9, 9), (12, 10), (37, 23), (200, 136)] {
        let (centre, neighbour, _) = panned_pair(width, height, [3, -2], 0.0);
        let field = jittered_field(width, height, [3, -2], 61);

        let stats = run(&centre, &neighbour, &camera, &field);

        let (quick_v, quick_area) = host_quick_noise(&stats.centre, &stats.neighbour, &camera, quantile);
        let (v, area) = host_level3_stats(&stats.centre, &stats.neighbour, &field);
        let quick = &stats.quick_words;
        let level3 = &stats.level3_words;
        let size = format!("{width}x{height}");

        assert_close(&size, "quick v", quick[0], quick_v);
        assert_close(&size, "quick area", quick[1], quick_area);
        assert_eq!(&quick[2..], &[SENTINEL; 3], "{size} quick wrote past its words");

        assert_eq!(
            &level3[..2],
            &quick[..2],
            "{size} level-3 changed the quick words"
        );
        assert_close(&size, "level-3 v", level3[2], v);
        assert_close(&size, "level-3 area", level3[3], area);
        assert_eq!(level3[4], SENTINEL, "{size} level-3 wrote the cut word");
    }
}

#[test]
fn stats_match_host_reference() {
    check_stats_match_host_reference(stats_on_cubecl);
}

/// Grain only right of `split`, so the pair is identical to its left.
fn grain_right_of(plate: &Plane, split: u32, seed: u32) -> Plane {
    let width = plate.width;
    let height = plate.height;
    let full_grain = grain(width, height, GRAIN_SIGMA, 0.0, seed);
    let samples = full_grain
        .samples
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let column = index as u32 % width;
            if column >= split { *value } else { 0.0 }
        })
        .collect();
    let partial_grain = Plane::new(width, height, samples);

    add(plate, &partial_grain)
}

pub(super) fn check_stats_match_host_reference_on_grain_free_regions(run: StatsRunner) {
    let (width, height) = (200, 136);
    let plates = fbm_frames(width, height, &[(0, 0)]);
    let quantile = PassParams::default().guide_quantile;
    let field = uniform_field(width, height, [0, 0]);

    for split in [120, 60] {
        let centre = grain_right_of(&plates[0], split, 71);
        let neighbour = grain_right_of(&plates[0], split, 72);

        let stats = run(&centre, &neighbour, &IDENTITY, &field);

        let (quick_v, quick_area) = host_quick_noise(&stats.centre, &stats.neighbour, &IDENTITY, quantile);
        let (v, area) = host_level3_stats(&stats.centre, &stats.neighbour, &field);
        let label = format!("split {split}");
        let quick = &stats.quick_words;
        let level3 = &stats.level3_words;

        assert_close(&label, "quick v", quick[0], quick_v);
        assert_close(&label, "quick area", quick[1], quick_area);
        assert_close(&label, "level-3 v", level3[2], v);
        assert_close(&label, "level-3 area", level3[3], area);
        assert!(
            quick[1].is_finite() && level3[3].is_finite(),
            "{label} area is not finite"
        );
    }
}

#[test]
fn stats_match_host_reference_on_grain_free_regions() {
    check_stats_match_host_reference_on_grain_free_regions(stats_on_cubecl);
}
