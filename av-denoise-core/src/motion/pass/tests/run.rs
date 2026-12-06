use cubecl::prelude::*;
use cubecl::server::Handle;

use super::fine::interior_blocks;
use super::fixtures::{GRAIN_SIGMA, add, fbm_frames, fbm_frames_at, grain, pass_lags, turning_frames};
use super::levels::{gpu_guide, read_f32, read_i32, upload};
use super::reference::{Affine, IDENTITY, Plane, VectorField, translation};
use super::run_reference::{FrameGuides, HostWindow, host_pass};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::{FINE, LEVELS, PassParams};
use crate::motion::pass::ring::{PAIR_STATS_WORDS, PassRing, window_lags};
use crate::motion::pass::run::{MotionPass, WindowFrames};
use crate::testing::test_client;

/// The ring depth of the tests, short enough that centres share slots.
pub(super) const RING_DEPTH: u32 = 3;

/// The pan per frame of the fast pan test, beyond level 1's reach at lag 2.
const FAST_PAN: i32 = 14;

/// How far inside the object a block must sit to count, half a level-1 block.
pub(super) const OBJECT_MARGIN: i32 = 32;

/// How far a block's vector plus offset may sit from the truth on each axis, in pixels.
const SUBPIXEL_TOLERANCE: f32 = 0.5;

/// The least share of interior blocks within [SUBPIXEL_TOLERANCE].
const SUBPIXEL_SHARE: f32 = 0.999;

/// How far any block's vector plus offset may sit from the truth on each axis, in pixels.
const WORST_TOLERANCE: f32 = 1.5;

/// The least share of interior blocks whose whole-pixel vector is exact.
const EXACT_SHARE: f32 = 0.99;

/// The stats word holding the cut flag.
const CUT_WORD: usize = 4;

/// The height of each letterbox bar in rows, enough that the bars hold the quick `v` quantile.
const LETTERBOX_BAR: u32 = 64;

/// The level of the letterbox bars, 16 code values in 8 bits.
const LETTERBOX_LEVEL: f32 = 16.0 / 255.0;

/// The bar height of the boxed cut tests, a third of their 384 rows across both bars.
const BOXED_BAR: u32 = 64;

/// The pillar width of the windowboxed cut test, three eighths of its 512 columns across both.
const BOXED_PILLAR: u32 = 96;

/// The subject of the turning test, three quarters of its 384 by 256 frame.
const TURNING_SUBJECT: Rect = [32, 16, 352, 240];

/// How far the turning subject turns per frame, 5 degrees in radians.
const TURN_PER_FRAME: f64 = 5.0 * std::f64::consts::PI / 180.0;

/// The grain of the turning test, 2 code values in 8 bits.
const TURNING_GRAIN: f32 = 2.0 / 255.0;

/// A clip on the GPU and the camera models every centre reads.
pub(super) struct Clip {
    pub(super) planes: Vec<Handle>,
    lag_models: Vec<Affine>,
    step_model: Affine,
    lag_cameras: Handle,
    step_cameras: Handle,
}

impl Clip {
    /// Uploads `frames`, with one camera model per lag and `step_model` for every adjacent pair.
    pub(super) fn new(
        client: &Client,
        frames: &[Plane],
        lag_models: Vec<Affine>,
        step_model: Affine,
    ) -> Self {
        let planes = frames
            .iter()
            .map(|frame| upload(client, &frame.samples))
            .collect();
        let lag_words: Vec<f32> = lag_models.iter().flatten().copied().collect();
        let lag_cameras = upload(client, &lag_words);
        let step_words: Vec<f32> = (0..frames.len()).flat_map(|_| step_model).collect();
        let step_cameras = upload(client, &step_words);

        Self {
            planes,
            lag_models,
            step_model,
            lag_cameras,
            step_cameras,
        }
    }

    /// The first and one past the last frame of the window around `centre`.
    fn window_range(&self, centre: u64, reach: u64) -> (usize, usize) {
        let first = centre.saturating_sub(reach) as usize;
        let last = (centre + reach + 1).min(self.planes.len() as u64) as usize;

        (first, last)
    }

    pub(super) fn run_centre(&self, client: &Client, pass: &mut MotionPass, centre: u64, reach: u64) {
        let (first, last) = self.window_range(centre, reach);

        self.run_window(client, pass, centre, first, last);
    }

    /// Runs `centre` over the frames from `first` to one before `last`.
    fn run_window(&self, client: &Client, pass: &mut MotionPass, centre: u64, first: usize, last: usize) {
        for (frame, plane) in self.planes.iter().enumerate().take(last).skip(first) {
            pass.add_frame(client, frame as u64, plane);
        }

        let window = WindowFrames {
            first: first as u64,
            frames: (last - first) as u32,
            lag_cameras: &self.lag_cameras,
            step_cameras: &self.step_cameras,
        };

        pass.run_centre(client, centre, &window).expect("pass failed");
    }
}

/// A grained frame per plate shift, each with its own grain.
pub(super) fn grained_frames(width: u32, height: u32, shifts: &[(i32, i32)], seed: u32) -> Vec<Plane> {
    let plates = fbm_frames(width, height, shifts);

    plates
        .iter()
        .enumerate()
        .map(|(index, plate)| {
            let frame_grain = grain(width, height, GRAIN_SIGMA, 0.0, seed + index as u32);
            add(plate, &frame_grain)
        })
        .collect()
}

/// One lag's ring slice, read back.
pub(super) struct LagSlice {
    pub(super) field: VectorField,
    pub(super) costs: Vec<f32>,
    pub(super) offsets: Vec<[f32; 2]>,
    pub(super) stats: Vec<f32>,
    pub(super) cut: u32,
}

/// The words of one ring slice, starting `offset` bytes in.
fn slice_words<T: Copy>(words: &[T], offset: usize, count: usize) -> Vec<T> {
    let start = offset / size_of::<T>();

    words[start..start + count].to_vec()
}

pub(super) fn read_slice(
    client: &Client,
    ring: &PassRing,
    grid: &PassGrid,
    centre: u64,
    lag: i32,
) -> LagSlice {
    let slot = ring.slot(centre);
    let blocks = grid.blocks() as usize;
    let vector_words = read_i32(client, &ring.vectors);
    let vector_offset = ring.vector_offset(slot, lag);
    let field_words = slice_words(&vector_words, vector_offset, blocks * 2);
    let field = VectorField::from_words(grid.blocks_x, grid.blocks_y, &field_words);
    let cost_words = read_f32(client, &ring.costs);
    let cost_offset = ring.cost_offset(slot, lag);
    let costs = slice_words(&cost_words, cost_offset, blocks);
    let offset_words = read_f32(client, &ring.offsets);
    let offset_offset = ring.offset_offset(slot, lag);
    let offset_pairs = slice_words(&offset_words, offset_offset, blocks * 2);
    let (pairs, _) = offset_pairs.as_chunks::<2>();
    let stats_words = read_f32(client, &ring.stats);
    let stats_offset = ring.stats_offset(slot, lag);
    let stats = slice_words(&stats_words, stats_offset, PAIR_STATS_WORDS as usize);
    let cut = stats[CUT_WORD].to_bits();

    LagSlice {
        field,
        costs,
        offsets: pairs.to_vec(),
        stats,
        cut,
    }
}

/// The bytes the pass writes for one centre, every lag's vectors, offsets, costs and stats.
fn centre_bytes(client: &Client, ring: &PassRing, grid: &PassGrid, centre: u64, lags: &[i32]) -> Vec<u8> {
    let slot = ring.slot(centre);
    let blocks = grid.blocks() as usize;
    let word = size_of::<u32>();
    let vectors = client.read_one(ring.vectors.clone()).expect("readback failed");
    let offsets = client.read_one(ring.offsets.clone()).expect("readback failed");
    let costs = client.read_one(ring.costs.clone()).expect("readback failed");
    let stats = client.read_one(ring.stats.clone()).expect("readback failed");

    let mut bytes = Vec::new();
    for lag in lags {
        let vector_start = ring.vector_offset(slot, *lag);
        let offset_start = ring.offset_offset(slot, *lag);
        let cost_start = ring.cost_offset(slot, *lag);
        let stats_start = ring.stats_offset(slot, *lag);
        let stats_len = PAIR_STATS_WORDS as usize * word;
        bytes.extend_from_slice(&vectors[vector_start..vector_start + blocks * 2 * word]);
        bytes.extend_from_slice(&offsets[offset_start..offset_start + blocks * 2 * word]);
        bytes.extend_from_slice(&costs[cost_start..cost_start + blocks * word]);
        bytes.extend_from_slice(&stats[stats_start..stats_start + stats_len]);
    }

    bytes
}

fn differing_bytes(expected: &[u8], actual: &[u8]) -> usize {
    assert_eq!(expected.len(), actual.len());

    expected
        .iter()
        .zip(actual)
        .filter(|(expected_byte, actual_byte)| expected_byte != actual_byte)
        .count()
}

/// `plate` with flat dark bars `bar` rows tall across its top and bottom.
fn letterboxed(plate: Plane, bar: u32) -> Plane {
    let width = plate.width as usize;
    let height = plate.height as usize;
    let mut samples = plate.samples;
    let bar_rows = bar as usize;
    for row in (0..bar_rows).chain(height - bar_rows..height) {
        samples[row * width..(row + 1) * width].fill(LETTERBOX_LEVEL);
    }

    Plane::new(plate.width, plate.height, samples)
}

/// `plate` with flat dark bars `bar` rows tall across its top and bottom and `pillar` columns wide
/// down its sides.
fn windowboxed(plate: Plane, bar: u32, pillar: u32) -> Plane {
    let width = plate.width as usize;
    let pillar_columns = pillar as usize;
    let mut samples = letterboxed(plate, bar).samples;
    for row in samples.chunks_mut(width) {
        row[..pillar_columns].fill(LETTERBOX_LEVEL);
        row[width - pillar_columns..].fill(LETTERBOX_LEVEL);
    }

    Plane::new(width as u32, (samples.len() / width) as u32, samples)
}

/// Runs centre 2 of a hard cut after frame 2, each frame boxed by `boxed`, and checks that lags
/// 1 and 2 read as cut and lags -1 and -2 do not.
fn assert_boxed_hard_cut(width: u32, height: u32, boxed: impl Fn(Plane) -> Plane) {
    let client = test_client();
    let reach = 2u32;
    let centre = 2u64;
    let plates = fbm_frames(width, height, &[(0, 0), (1000, 700)]);
    let frames: Vec<Plane> = (0..6u32)
        .map(|frame| {
            let plate = &plates[usize::from(frame >= 3)];
            let frame_grain = grain(width, height, GRAIN_SIGMA, 0.0, 300 + frame);
            let grained = add(plate, &frame_grain);
            boxed(grained)
        })
        .collect();

    let lags = pass_lags(reach);
    let lag_models = vec![IDENTITY; lags.len()];
    let clip = Clip::new(&client, &frames, lag_models, IDENTITY);
    let params = PassParams::default();
    let mut pass = MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");

    clip.run_centre(&client, &mut pass, centre, u64::from(reach));

    let grid = PassGrid::for_level(width, height, &FINE);
    for (lag, expected) in [(-2, 0), (-1, 0), (1, 1), (2, 1)] {
        let slice = read_slice(&client, pass.ring(), &grid, centre, lag);
        assert_eq!(slice.cut, expected, "lag {lag}");
    }
}

/// A rectangle of the centre frame as left, top, right and bottom edges in pixels.
pub(super) type Rect = [i32; 4];

/// A textured object over a still textured background, moving by `motion` px per frame.
///
/// The object covers `rect` in frame `centre` and carries its own texture with it.
pub(super) fn moving_object(
    width: u32,
    height: u32,
    rect: Rect,
    frames: i32,
    centre: i32,
    motion: [i32; 2],
) -> Vec<Plane> {
    let background = fbm_frames(width, height, &[(500, 300)]).remove(0);
    let shifts: Vec<(i32, i32)> = (0..frames)
        .map(|frame| (motion[0] * (frame - centre), motion[1] * (frame - centre)))
        .collect();
    let objects = fbm_frames(width, height, &shifts);

    let mut planes = Vec::with_capacity(frames as usize);
    for (frame, object) in objects.iter().enumerate() {
        let (shift_x, shift_y) = shifts[frame];
        let mut samples = background.samples.clone();
        for y in rect[1] + shift_y..rect[3] + shift_y {
            for x in rect[0] + shift_x..rect[2] + shift_x {
                let index = (y * width as i32 + x) as usize;
                samples[index] = object.samples[index];
            }
        }

        let plate = Plane::new(width, height, samples);
        let frame_grain = grain(width, height, GRAIN_SIGMA, 0.0, 200 + frame as u32);
        let grained = add(&plate, &frame_grain);
        planes.push(grained);
    }

    planes
}

/// The fine blocks whose footprint, grown by `margin` px on every side, lies inside `rect`.
pub(super) fn blocks_inside(grid: &PassGrid, rect: Rect, margin: i32) -> Vec<(u32, u32)> {
    let block = FINE.block as i32;

    let mut blocks = Vec::new();
    for block_y in 0..grid.blocks_y {
        for block_x in 0..grid.blocks_x {
            let (origin_x, origin_y) = grid.block_origin(block_x, block_y);
            let fits_x = origin_x - margin >= rect[0] && origin_x + block + margin <= rect[2];
            let fits_y = origin_y - margin >= rect[1] && origin_y + block + margin <= rect[3];
            if fits_x && fits_y {
                blocks.push((block_x, block_y));
            }
        }
    }

    blocks
}

#[test]
fn fast_pan_is_tracked_at_lag_four() {
    let client = test_client();
    let (width, height) = (512, 256);
    let reach = 4u32;
    let centre = 4u64;
    let object: Rect = [144, 48, 368, 208];
    let frames = moving_object(width, height, object, 9, centre as i32, [FAST_PAN, 0]);

    // The camera follows the still background, so only the extrapolated seed reaches the object
    // from lag 2 out.
    let lags = pass_lags(reach);
    let lag_models = vec![IDENTITY; lags.len()];
    let clip = Clip::new(&client, &frames, lag_models, IDENTITY);
    let params = PassParams::default();
    let mut pass = MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");

    clip.run_centre(&client, &mut pass, centre, u64::from(reach));

    let grid = PassGrid::for_level(width, height, &FINE);
    let interior = blocks_inside(&grid, object, OBJECT_MARGIN);
    assert!(!interior.is_empty(), "no fine block lies inside the object");

    for lag in [-4, 4] {
        let truth = [FAST_PAN * lag, 0];
        let slice = read_slice(&client, pass.ring(), &grid, centre, lag);

        for (block_x, block_y) in &interior {
            let vector = slice.field.at(*block_x as i32, *block_y as i32);
            assert_eq!(vector, truth, "lag {lag} block ({block_x}, {block_y})");
        }

        assert_eq!(slice.cut, 0, "lag {lag} reads as cut");
    }
}

/// The pass's motion is the vector plus its offset. A 1 px vector miss under the grain bound and
/// blocks with weak texture along one axis are expected, so the test bounds shares and the worst.
#[test]
fn fast_whole_frame_pan_is_tracked_at_lag_four() {
    let client = test_client();
    let (width, height) = (384, 192);
    let reach = 4u32;
    let centre = 4u64;
    let shifts: Vec<(i32, i32)> = (0..=8).map(|frame| (FAST_PAN * (frame - 4), 0)).collect();
    let frames = grained_frames(width, height, &shifts, 200);

    // Only lags -1 and +1 and the adjacent pairs know the pan, so lags 2 to 4 rely on the
    // extrapolated seed and the pooled quick stats.
    let lags = pass_lags(reach);
    let lag_models: Vec<Affine> = lags
        .iter()
        .map(|lag| match lag.abs() {
            1 => translation((FAST_PAN * lag) as f32, 0.0),
            _ => IDENTITY,
        })
        .collect();
    let step_model = translation(FAST_PAN as f32, 0.0);
    let clip = Clip::new(&client, &frames, lag_models, step_model);
    let params = PassParams::default();
    let mut pass = MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");

    clip.run_centre(&client, &mut pass, centre, u64::from(reach));

    let grid = PassGrid::for_level(width, height, &FINE);
    for lag in pass_lags(reach) {
        let truth = [FAST_PAN * lag, 0];
        let slice = read_slice(&client, pass.ring(), &grid, centre, lag);
        let interior = interior_blocks(&grid, truth, 16);
        assert!(!interior.is_empty(), "lag {lag} has no interior block");

        let mut exact = 0;
        let mut close = 0;
        for (block_x, block_y) in &interior {
            let index = (block_y * grid.blocks_x + block_x) as usize;
            let vector = slice.field.vectors[index];
            let offset = slice.offsets[index];
            let found_x = vector[0] as f32 + offset[0];
            let found_y = vector[1] as f32 + offset[1];
            let error_x = (found_x - truth[0] as f32).abs();
            let error_y = (found_y - truth[1] as f32).abs();
            assert!(
                error_x <= WORST_TOLERANCE && error_y <= WORST_TOLERANCE,
                "lag {lag} block ({block_x}, {block_y}) reads {vector:?} + {offset:?}"
            );

            if error_x <= SUBPIXEL_TOLERANCE && error_y <= SUBPIXEL_TOLERANCE {
                close += 1;
            }

            if vector == truth {
                exact += 1;
            }
        }

        let blocks = interior.len() as f32;
        let close_share = close as f32 / blocks;
        assert!(
            close_share >= SUBPIXEL_SHARE,
            "lag {lag}: {close} of {blocks} blocks within {SUBPIXEL_TOLERANCE} px"
        );

        let exact_share = exact as f32 / blocks;
        assert!(
            exact_share >= EXACT_SHARE,
            "lag {lag}: {exact} of {blocks} vectors exact"
        );
        assert_eq!(slice.cut, 0, "lag {lag} reads as cut");
    }
}

#[test]
fn cut_flag_on_a_hard_cut() {
    let client = test_client();
    let (width, height) = (256, 192);
    let reach = 2u32;
    let centre = 2u64;
    let plates = fbm_frames(width, height, &[(0, 0), (1000, 700)]);
    let frames: Vec<Plane> = (0..6u32)
        .map(|frame| {
            let plate = &plates[usize::from(frame >= 3)];
            let frame_grain = grain(width, height, GRAIN_SIGMA, 0.0, 300 + frame);
            add(plate, &frame_grain)
        })
        .collect();
    let lags = pass_lags(reach);
    let lag_models = vec![IDENTITY; lags.len()];
    let clip = Clip::new(&client, &frames, lag_models, IDENTITY);
    let params = PassParams::default();
    let mut pass = MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");

    clip.run_centre(&client, &mut pass, centre, u64::from(reach));

    let grid = PassGrid::for_level(width, height, &FINE);
    for (lag, expected) in [(-2, 0), (-1, 0), (1, 1), (2, 1)] {
        let slice = read_slice(&client, pass.ring(), &grid, centre, lag);
        assert_eq!(slice.cut, expected, "lag {lag}");
    }
}

#[test]
fn a_letterboxed_hard_cut_reads_as_cut() {
    assert_boxed_hard_cut(512, 384, |frame| letterboxed(frame, BOXED_BAR));
}

#[test]
fn a_windowboxed_hard_cut_reads_as_cut() {
    assert_boxed_hard_cut(512, 384, |frame| windowboxed(frame, BOXED_BAR, BOXED_PILLAR));
}

#[test]
fn pass_is_a_function_of_the_window() {
    let client = test_client();
    let (width, height) = (200, 136);
    let reach = 2u32;
    let pan = (3, -2);
    let shifts: Vec<(i32, i32)> = (0..8).map(|frame| (pan.0 * frame, pan.1 * frame)).collect();
    let mut frames = grained_frames(width, height, &shifts, 400);

    // Frames 6 and 7 come from elsewhere on the plate, so history crosses a cut.
    let elsewhere_shifts: Vec<(i32, i32)> = (6..8).map(|frame| (900 + pan.0 * frame, -600)).collect();
    let elsewhere = grained_frames(width, height, &elsewhere_shifts, 406);
    frames.truncate(6);
    frames.extend(elsewhere);

    let lags = pass_lags(reach);
    let lag_models: Vec<Affine> = lags
        .iter()
        .map(|lag| translation((pan.0 * lag) as f32, (pan.1 * lag) as f32))
        .collect();
    let step_model = translation(pan.0 as f32, pan.1 as f32);
    let clip = Clip::new(&client, &frames, lag_models, step_model);
    let params = PassParams::default();
    let grid = PassGrid::for_level(width, height, &FINE);
    let centre = 5u64;

    let mut cold = MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");
    clip.run_centre(&client, &mut cold, centre, u64::from(reach));
    let cold_bytes = centre_bytes(&client, cold.ring(), &grid, centre, &lags);
    let crossing = read_slice(&client, cold.ring(), &grid, centre, 1);
    assert_eq!(crossing.cut, 1, "lag 1 does not cross the cut");

    let mut streamed =
        MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");
    for frame in 0..=centre {
        clip.run_centre(&client, &mut streamed, frame, u64::from(reach));
    }

    let streamed_bytes = centre_bytes(&client, streamed.ring(), &grid, centre, &lags);
    let differing = differing_bytes(&cold_bytes, &streamed_bytes);
    assert_eq!(differing, 0, "{differing} of {} bytes differ", cold_bytes.len());
}

#[test]
fn reset_forgets_earlier_pictures() {
    let client = test_client();
    let (width, height) = (200, 136);
    let reach = 2u32;
    let pan = (3, -2);
    let shifts: Vec<(i32, i32)> = (0..6).map(|frame| (pan.0 * frame, pan.1 * frame)).collect();
    let earlier_frames = grained_frames(width, height, &shifts, 600);
    let moved_shifts: Vec<(i32, i32)> = shifts.iter().map(|shift| (shift.0 + 40, shift.1 + 25)).collect();
    let later_frames = grained_frames(width, height, &moved_shifts, 700);

    let lags = pass_lags(reach);
    let lag_models: Vec<Affine> = lags
        .iter()
        .map(|lag| translation((pan.0 * lag) as f32, (pan.1 * lag) as f32))
        .collect();
    let step_model = translation(pan.0 as f32, pan.1 as f32);
    let earlier = Clip::new(&client, &earlier_frames, lag_models.clone(), step_model);
    let later = Clip::new(&client, &later_frames, lag_models, step_model);
    let params = PassParams::default();
    let grid = PassGrid::for_level(width, height, &FINE);
    let centre = 3u64;

    let mut cold = MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");
    later.run_centre(&client, &mut cold, centre, u64::from(reach));
    let cold_bytes = centre_bytes(&client, cold.ring(), &grid, centre, &lags);

    let mut reused = MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");
    for frame in 0..=centre {
        earlier.run_centre(&client, &mut reused, frame, u64::from(reach));
    }

    reused.reset();
    later.run_centre(&client, &mut reused, centre, u64::from(reach));

    let reused_bytes = centre_bytes(&client, reused.ring(), &grid, centre, &lags);
    let differing = differing_bytes(&cold_bytes, &reused_bytes);
    assert_eq!(differing, 0, "{differing} of {} bytes differ", cold_bytes.len());
}

#[test]
fn lags_outside_the_window_are_zeroed() {
    let client = test_client();
    let (width, height) = (200, 136);
    let reach = 2u32;
    let pan = (3, -2);
    let shifts: Vec<(i32, i32)> = (0..8).map(|frame| (pan.0 * frame, pan.1 * frame)).collect();
    let frames = grained_frames(width, height, &shifts, 800);
    let lags = pass_lags(reach);
    let lag_models: Vec<Affine> = lags
        .iter()
        .map(|lag| translation((pan.0 * lag) as f32, (pan.1 * lag) as f32))
        .collect();
    let step_model = translation(pan.0 as f32, pan.1 as f32);
    let clip = Clip::new(&client, &frames, lag_models, step_model);
    let params = PassParams::default();
    let grid = PassGrid::for_level(width, height, &FINE);
    let mut pass = MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");

    // Centre 4 fills the ring slot that centre 1 then takes, whose lag -2 lies before frame 0.
    clip.run_centre(&client, &mut pass, 4, u64::from(reach));
    clip.run_centre(&client, &mut pass, 1, u64::from(reach));

    let slice = read_slice(&client, pass.ring(), &grid, 1, -2);
    let zero_vectors = slice.field.vectors.iter().all(|vector| *vector == [0, 0]);
    assert!(zero_vectors, "the vectors are not zero");

    let zero_offsets = slice.offsets.iter().all(|offset| *offset == [0.0, 0.0]);
    assert!(zero_offsets, "the offsets are not zero");

    let zero_costs = slice.costs.iter().all(|cost| *cost == 0.0);
    assert!(zero_costs, "the costs are not zero");
    assert_eq!(slice.stats[..CUT_WORD], [0.0; CUT_WORD], "the stats are not zero");
    assert_eq!(slice.cut, 1, "the lag does not read as cut");
}

/// A grain-free pan across a letterboxed frame. The flat bars hold the quick `v` at zero while the
/// sub-pixel part of the pan leaves a residual far below the grain floor.
#[test]
fn grain_free_pan_reads_no_cut() {
    let client = test_client();
    let (width, height) = (384, 256);
    let reach = 2u32;
    let centre = 2u64;
    let shifts: Vec<(f64, f64)> = (0..5).map(|frame| (2.02 * f64::from(frame), 0.0)).collect();
    let plates = fbm_frames_at(width, height, &shifts);
    let frames: Vec<Plane> = plates
        .into_iter()
        .map(|plate| letterboxed(plate, LETTERBOX_BAR))
        .collect();

    let lags = pass_lags(reach);
    let lag_models: Vec<Affine> = lags
        .iter()
        .map(|lag| translation((2 * lag) as f32, 0.0))
        .collect();
    let step_model = translation(2.0, 0.0);
    let clip = Clip::new(&client, &frames, lag_models, step_model);
    let params = PassParams::default();
    let mut pass = MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");

    clip.run_centre(&client, &mut pass, centre, u64::from(reach));

    let grid = PassGrid::for_level(width, height, &FINE);
    for lag in lags {
        let slice = read_slice(&client, pass.ring(), &grid, centre, lag);
        assert_eq!(slice.cut, 0, "lag {lag} reads as cut");
    }
}

#[test]
fn an_edge_centre_tracks_a_fast_pan_at_twice_the_reach() {
    let client = test_client();
    let (width, height) = (384, 192);
    let reach = 2u32;
    let centre = 0u64;
    let shifts: Vec<(i32, i32)> = (0..=4).map(|frame| (FAST_PAN * frame, 0)).collect();
    let frames = grained_frames(width, height, &shifts, 900);

    // The window holds lags 1 to 4, and only lag 1 knows the pan, so lag 4 relies on the seeds.
    let lags = window_lags(0, 5);
    let lag_models: Vec<Affine> = lags
        .iter()
        .map(|lag| match lag {
            1 => translation(FAST_PAN as f32, 0.0),
            _ => IDENTITY,
        })
        .collect();
    let step_model = translation(FAST_PAN as f32, 0.0);
    let clip = Clip::new(&client, &frames, lag_models, step_model);
    let params = PassParams::default();
    let mut pass = MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");

    clip.run_window(&client, &mut pass, centre, 0, 5);

    let grid = PassGrid::for_level(width, height, &FINE);
    let far_lag = 2 * reach as i32;
    let truth = [FAST_PAN * far_lag, 0];
    let slice = read_slice(&client, pass.ring(), &grid, centre, far_lag);
    let interior = interior_blocks(&grid, truth, 16);
    assert!(!interior.is_empty(), "lag {far_lag} has no interior block");

    let exact = interior
        .iter()
        .filter(|(block_x, block_y)| slice.field.at(*block_x as i32, *block_y as i32) == truth)
        .count();
    let exact_share = exact as f32 / interior.len() as f32;
    assert!(
        exact_share >= EXACT_SHARE,
        "lag {far_lag}: {exact} of {} vectors exact",
        interior.len()
    );
    assert_eq!(slice.cut, 0, "lag {far_lag} reads as cut");
    assert!(pass.holds_lag(centre, 4), "the ring does not hold lag 4");
    assert!(!pass.holds_lag(centre, 5), "the ring holds a lag past the window");
}

/// A grain-free pan with a sub-pixel part, whose residual sits below one code value.
#[test]
fn clean_sub_pixel_pan_reads_no_cut() {
    let client = test_client();
    let (width, height) = (384, 256);
    let reach = 2u32;
    let centre = 2u64;
    let shifts: Vec<(f64, f64)> = (0..5).map(|frame| (2.37 * f64::from(frame), 0.0)).collect();
    let frames = fbm_frames_at(width, height, &shifts);

    let lags = pass_lags(reach);
    let lag_models: Vec<Affine> = lags
        .iter()
        .map(|lag| translation((2 * lag) as f32, 0.0))
        .collect();
    let step_model = translation(2.0, 0.0);
    let clip = Clip::new(&client, &frames, lag_models, step_model);
    let params = PassParams::default();
    let mut pass = MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");

    clip.run_centre(&client, &mut pass, centre, u64::from(reach));

    let grid = PassGrid::for_level(width, height, &FINE);
    for lag in lags {
        let slice = read_slice(&client, pass.ring(), &grid, centre, lag);
        assert_eq!(slice.cut, 0, "lag {lag} reads as cut");
    }
}

/// Most level-1 blocks match well above the grain but far below unrelated content.
#[test]
fn a_turning_subject_reads_no_cut() {
    let client = test_client();
    let (width, height) = (384, 256);
    let reach = 2u32;
    let centre = 2u64;
    let angles: Vec<f64> = (0..5).map(|frame| TURN_PER_FRAME * f64::from(frame)).collect();
    let plates = turning_frames(width, height, TURNING_SUBJECT, &angles);
    let frames: Vec<Plane> = plates
        .iter()
        .enumerate()
        .map(|(index, plate)| {
            let frame_grain = grain(width, height, TURNING_GRAIN, 0.0, 700 + index as u32);
            add(plate, &frame_grain)
        })
        .collect();

    let lags = pass_lags(reach);
    let lag_models = vec![IDENTITY; lags.len()];
    let clip = Clip::new(&client, &frames, lag_models, IDENTITY);
    let params = PassParams::default();
    let mut pass = MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");

    clip.run_centre(&client, &mut pass, centre, u64::from(reach));

    let grid = PassGrid::for_level(width, height, &FINE);
    for lag in lags {
        let slice = read_slice(&client, pass.ring(), &grid, centre, lag);
        assert_eq!(slice.cut, 0, "lag {lag} reads as cut");
    }
}

#[test]
fn run_matches_host_pass() {
    assert_run_matches_host(2, 0, 5);
}

#[test]
fn an_off_centre_run_matches_host_pass() {
    assert_run_matches_host(0, 0, 5);
}

/// Runs `centre` over the frames from `first` to one before `last`, and checks every lag against
/// the host pass.
fn assert_run_matches_host(centre: u64, first: usize, last: usize) {
    let client = test_client();
    let (width, height) = (160, 120);
    let reach = 2u32;
    let pan = (2, 1);
    let shifts: Vec<(i32, i32)> = (0..4).map(|frame| (pan.0 * frame, pan.1 * frame)).collect();
    let mut frames = grained_frames(width, height, &shifts, 500);

    // The last frame comes from elsewhere on the plate, so the lag to it crosses a cut.
    let elsewhere = grained_frames(width, height, &[(900, -600)], 504);
    frames.extend(elsewhere);

    let centre_index = centre as usize - first;
    let lags = window_lags(centre_index as u32, (last - first) as u32);
    let lag_models: Vec<Affine> = lags
        .iter()
        .map(|lag| {
            let shift_x = 2.6 * *lag as f32;
            let shift_y = 0.6 * *lag as f32;
            [1.004, 0.0, 0.0, 1.004, shift_x, shift_y]
        })
        .collect();
    let step_model = translation(2.0, 1.0);
    let clip = Clip::new(&client, &frames, lag_models, step_model);
    let params = PassParams::default();
    let mut pass = MotionPass::new(&client, width, height, reach, RING_DEPTH, params).expect("pass builds");

    clip.run_window(&client, &mut pass, centre, first, last);

    let mut guides: Vec<FrameGuides> = Vec::with_capacity(last - first);
    for plane in &clip.planes[first..last] {
        let mut frame_guides = Vec::with_capacity(LEVELS.len());
        for level in &LEVELS {
            let (_, guide) = gpu_guide(&client, plane, width, height, level);
            frame_guides.push(guide);
        }

        guides.push(frame_guides);
    }

    let step_cameras = vec![clip.step_model; guides.len() - 1];
    let window = HostWindow {
        guides: &guides,
        centre_index,
        lags: &lags,
        lag_cameras: &clip.lag_models,
        step_cameras: &step_cameras,
        coarse: true,
    };
    let host = host_pass(&window, &params);

    let grid = PassGrid::for_level(width, height, &FINE);
    for (index, lag) in lags.iter().enumerate() {
        let slice = read_slice(&client, pass.ring(), &grid, centre, *lag);
        let expected = host.lags[index].as_ref().expect("every lag lies in the window");
        assert_eq!(slice.field, expected.field, "lag {lag} vectors");
        assert_eq!(slice.cut, host.cuts[index], "lag {lag} cut");

        let host_words = [
            expected.stats.quick_v,
            expected.stats.quick_area,
            expected.stats.v,
            expected.stats.area,
        ];
        for (word, (gpu_value, host_value)) in slice.stats.iter().zip(&host_words).enumerate() {
            let scale = host_value.abs().max(1e-12);
            let relative = (gpu_value - host_value).abs() / scale;
            assert!(
                relative <= 1e-3,
                "lag {lag} stats word {word}: gpu {gpu_value} host {host_value}"
            );
        }

        for (block, (gpu_cost, host_cost)) in slice.costs.iter().zip(&expected.costs).enumerate() {
            let scale = host_cost.abs().max(1e-6);
            let relative = (gpu_cost - host_cost).abs() / scale;
            assert!(
                relative <= 1e-3,
                "lag {lag} block {block}: gpu cost {gpu_cost} host {host_cost}"
            );
        }

        for (block, (gpu_offset, host_offset)) in slice.offsets.iter().zip(&expected.offsets).enumerate() {
            let gap_x = (gpu_offset[0] - host_offset[0]).abs();
            let gap_y = (gpu_offset[1] - host_offset[1]).abs();
            assert!(
                gap_x <= 1e-3 && gap_y <= 1e-3,
                "lag {lag} block {block}: gpu offset {gpu_offset:?} host {host_offset:?}"
            );
        }
    }

    let cut_lags = host.cuts.iter().filter(|cut| **cut == 1).count();
    assert!(
        cut_lags > 0 && cut_lags < lags.len(),
        "{cut_lags} of {} lags cut",
        lags.len()
    );
}
