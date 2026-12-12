use super::clip::{Clip, PassBackend};
use super::fixtures::pass_lags;
use super::reference::{Affine, IDENTITY, Plane, VectorField, translation};
use super::run::RustGpuPasses;
use super::run_checks::{
    OBJECT_MARGIN,
    Rect,
    backend_guides,
    blocks_inside,
    grained_frames,
    is_cell_aligned,
    moving_object,
};
use super::run_reference::{HostWindow, host_pass};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{FINE, PassParams};

/// The motion of the fast object per frame, past level 1's reach around the camera.
const FAST_MOTION: [i32; 2] = [30, 12];

/// The fast object, about 200 px square in the middle of its 512 by 384 frame.
const FAST_OBJECT: Rect = [156, 92, 356, 292];

/// How far inside the fast object a block must sit to count, half a level-1 block plus a fine
/// block.
///
/// Levels 2 and 3 predict from the median of the level-1 blocks around their parent, and the outer
/// ones straddle the object's edge.
const FAST_MARGIN: i32 = OBJECT_MARGIN + FINE.block as i32;

/// How far a fast object block's vector plus offset may sit from the truth on each axis, in pixels.
const FAST_TOLERANCE: f32 = 1.0;

/// How far the GPU pass's motion may sit from the host pass's, in pixels.
const HOST_TOLERANCE: f32 = 1e-3;

/// The whole-frame pan per frame of the camera path test.
const PAN: [i32; 2] = [4, 2];

/// How far the camera path test's motion may sit from the pass without the coarse level, in pixels.
const PAN_TOLERANCE: f32 = 0.25;

/// A block's whole-pixel vector plus its sub-pixel offset.
fn block_motion(vector: [i32; 2], offset: [f32; 2]) -> [f32; 2] {
    [vector[0] as f32 + offset[0], vector[1] as f32 + offset[1]]
}

pub(crate) fn check_a_fast_object_on_a_still_background_is_tracked<B: PassBackend>(backend: &B) {
    let (width, height) = (512, 384);
    let reach = 2u32;
    let centre = 2u64;
    let frames = moving_object(width, height, FAST_OBJECT, 5, centre as i32, FAST_MOTION);

    // The camera follows the still background, so only the coarse level reaches the object at
    // lag 1.
    let lags = pass_lags(reach);
    let lag_models = vec![IDENTITY; lags.len()];
    let clip = Clip::new(backend, &frames, lag_models, IDENTITY);
    let params = PassParams::default();
    let mut pass = backend.new_pass(width, height, reach, params);

    clip.run_centre(&mut pass, centre, u64::from(reach));

    let grid = PassGrid::for_level(width, height, &FINE);
    let interior = blocks_inside(&grid, FAST_OBJECT, FAST_MARGIN);
    assert!(!interior.is_empty(), "no fine block lies inside the object");

    for lag in [-2, -1, 1, 2] {
        let truth_x = (FAST_MOTION[0] * lag) as f32;
        let truth_y = (FAST_MOTION[1] * lag) as f32;
        let slice = backend.read_slice(&pass, &grid, centre, lag);

        for (block_x, block_y) in &interior {
            let index = (block_y * grid.blocks_x + block_x) as usize;
            let vector = slice.field.vectors[index];
            let offset = slice.offsets[index];
            let motion = block_motion(vector, offset);
            let error_x = (motion[0] - truth_x).abs();
            let error_y = (motion[1] - truth_y).abs();
            assert!(
                error_x <= FAST_TOLERANCE && error_y <= FAST_TOLERANCE,
                "lag {lag} block ({block_x}, {block_y}) reads {vector:?} + {offset:?}"
            );
        }

        assert_eq!(slice.cut, 0, "lag {lag} reads as cut");
    }
}

/// A clip whose every centre runs with the same camera models, and the window the tests run.
struct StillOrPan {
    /// The clip's frames.
    frames: Vec<Plane>,
    /// One model per lag of the window around frame 2.
    lag_models: Vec<Affine>,
    /// The model of every adjacent pair.
    step_model: Affine,
}

/// Runs the pass on `clip` around frame 2 with reach 2, and checks every lag's motion against the
/// host pass without the coarse level.
///
/// It returns the pass's fine field of each lag in [pass_lags] order.
fn assert_matches_without_coarse<B: PassBackend>(
    backend: &B,
    clip: &StillOrPan,
    tolerance: f32,
) -> Vec<VectorField> {
    let width = clip.frames[0].width;
    let height = clip.frames[0].height;
    let reach = 2u32;
    let centre = 2u64;
    let lags = pass_lags(reach);
    let backend_clip = Clip::new(backend, &clip.frames, clip.lag_models.clone(), clip.step_model);
    let params = PassParams::default();
    let mut pass = backend.new_pass(width, height, reach, params);

    backend_clip.run_centre(&mut pass, centre, u64::from(reach));

    let guides = backend_guides(backend, &clip.frames);
    let step_cameras = vec![clip.step_model; guides.len() - 1];
    let window = HostWindow {
        guides: &guides,
        centre_index: centre as usize,
        lags: &lags,
        lag_cameras: &clip.lag_models,
        step_cameras: &step_cameras,
        coarse: false,
    };
    let before = host_pass(&window, &params);

    let grid = PassGrid::for_level(width, height, &FINE);
    let mut fields = Vec::with_capacity(lags.len());
    for (index, lag) in lags.iter().enumerate() {
        let slice = backend.read_slice(&pass, &grid, centre, *lag);
        let expected = before.lags[index].as_ref().expect("every lag lies in the window");
        let blocks = slice.field.vectors.iter().zip(&slice.offsets);
        let expected_blocks = expected.field.vectors.iter().zip(&expected.offsets);

        for (block, (found, earlier)) in blocks.zip(expected_blocks).enumerate() {
            let block_x = block as u32 % grid.blocks_x;
            let block_y = block as u32 / grid.blocks_x;
            if is_cell_aligned(block_x, block_y) {
                let found_motion = block_motion(*found.0, *found.1);
                let earlier_motion = block_motion(*earlier.0, *earlier.1);
                let gap_x = (found_motion[0] - earlier_motion[0]).abs();
                let gap_y = (found_motion[1] - earlier_motion[1]).abs();
                assert!(
                    gap_x <= tolerance && gap_y <= tolerance,
                    "lag {lag} block ({block_x}, {block_y}): {found:?} against {earlier:?} without the coarse level"
                );
            } else {
                assert_eq!(
                    *found.1,
                    [0.0, 0.0],
                    "lag {lag} odd block ({block_x}, {block_y}): offset {:?}",
                    found.1
                );
            }
        }

        fields.push(slice.field);
    }

    fields
}

/// The pass already reads a few 1 px vectors on this plate's flattest blocks without the coarse
/// level, so the test pins the field to that pass and bounds every vector by 1 px.
pub(crate) fn check_a_still_scene_matches_the_pass_without_the_coarse_level<B: PassBackend>(backend: &B) {
    let shifts = vec![(0, 0); 5];
    let lags = pass_lags(2);
    let clip = StillOrPan {
        frames: grained_frames(192, 144, &shifts, 300),
        lag_models: vec![IDENTITY; lags.len()],
        step_model: IDENTITY,
    };

    let fields = assert_matches_without_coarse(backend, &clip, HOST_TOLERANCE);

    for (lag, field) in lags.iter().zip(&fields) {
        for (block, vector) in field.vectors.iter().enumerate() {
            let still = vector[0].abs() <= 1 && vector[1].abs() <= 1;
            assert!(still, "lag {lag} block {block} reads {vector:?}");
        }
    }
}

pub(crate) fn check_a_pan_matches_today<B: PassBackend>(backend: &B) {
    let shifts: Vec<(i32, i32)> = (0..5).map(|frame| (PAN[0] * frame, PAN[1] * frame)).collect();
    let lag_models = pass_lags(2)
        .iter()
        .map(|lag| translation((PAN[0] * lag) as f32, (PAN[1] * lag) as f32))
        .collect();
    let clip = StillOrPan {
        frames: grained_frames(192, 144, &shifts, 400),
        lag_models,
        step_model: translation(PAN[0] as f32, PAN[1] as f32),
    };

    assert_matches_without_coarse(backend, &clip, PAN_TOLERANCE);
}

#[test]
fn a_fast_object_on_a_still_background_is_tracked_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_a_fast_object_on_a_still_background_is_tracked(&backend);
}

#[test]
fn a_still_scene_matches_the_pass_without_the_coarse_level_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_a_still_scene_matches_the_pass_without_the_coarse_level(&backend);
}

#[test]
fn a_pan_matches_today_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_a_pan_matches_today(&backend);
}

#[test]
fn subpixel_fallback_matches_host_when_clip_reaches_two_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    let (width, height) = (160, 120);
    let reach = 2u32;
    let centre = 2u64;
    let pan = (2, 1);
    let shifts: Vec<(i32, i32)> = (0..5).map(|frame| (pan.0 * frame, pan.1 * frame)).collect();
    let frames = grained_frames(width, height, &shifts, 520);
    let lags = pass_lags(reach);
    let lag_models: Vec<Affine> = lags
        .iter()
        .map(|lag| translation((pan.0 * lag) as f32, (pan.1 * lag) as f32))
        .collect();
    let step_model = translation(pan.0 as f32, pan.1 as f32);
    let clip = Clip::new(&backend, &frames, lag_models, step_model);
    let params = PassParams {
        lk_clip: 2.5,
        ..PassParams::default()
    };
    let mut pass = backend.new_pass(width, height, reach, params);

    clip.run_centre(&mut pass, centre, u64::from(reach));

    let guides = backend_guides(&backend, &clip.frames);
    let step_cameras = vec![clip.step_model; guides.len() - 1];
    let window = HostWindow {
        guides: &guides,
        centre_index: centre as usize,
        lags: &lags,
        lag_cameras: &clip.lag_models,
        step_cameras: &step_cameras,
        coarse: true,
    };
    let host = host_pass(&window, &params);
    let grid = PassGrid::for_level(width, height, &FINE);

    for (index, lag) in lags.iter().enumerate() {
        let slice = backend.read_slice(&pass, &grid, centre, *lag);
        let expected = host.lags[index].as_ref().expect("every lag lies in the window");

        for (block, (gpu_offset, host_offset)) in slice.offsets.iter().zip(&expected.offsets).enumerate() {
            let block_x = block as u32 % grid.blocks_x;
            let block_y = block as u32 / grid.blocks_x;
            if is_cell_aligned(block_x, block_y) {
                let gap_x = (gpu_offset[0] - host_offset[0]).abs();
                let gap_y = (gpu_offset[1] - host_offset[1]).abs();
                assert!(
                    gap_x <= HOST_TOLERANCE && gap_y <= HOST_TOLERANCE,
                    "lag {lag} block ({block_x}, {block_y}): gpu {gpu_offset:?} host {host_offset:?}"
                );
            } else {
                assert_eq!(
                    *gpu_offset,
                    [0.0, 0.0],
                    "lag {lag} odd block ({block_x}, {block_y}): offset {gpu_offset:?}"
                );
            }
        }
    }
}
