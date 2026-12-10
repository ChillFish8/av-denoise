use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::engine::{
    ChromaLayout,
    ChromaSiting,
    DevicePlane,
    Engine,
    EngineSpec,
    Geometry,
    PassSpec,
    SampleFormat,
};
use crate::motion::global::producer::{REFIT_LEVELS, SEARCH_RADIUS};
use crate::motion::global::{MODEL_WORDS, ModelRing, PairModelProducer};
use crate::nl4d::Nl4dOptions;
use crate::nlmeans::{DenoisingMode, HqParams, NlmeansAlgorithm, NlmeansHqOptions, NlmeansOptions};
use crate::tune::EngineKernels;
use crate::tune::gpu::read_f32;
use crate::tune::tests::fixtures::{hashed_unit, noisy_field_over, upload};
use crate::tune::tests::runtime::test_client;

pub(crate) const WIDTH: u32 = 960;
pub(crate) const HEIGHT: u32 = 540;
pub(crate) const RING_DEPTH: u32 = 4;
const PAN_TOLERANCE: f64 = 0.1;
/// Block vectors are whole pixels, so a fractional pan fits to the nearest pixel.
const SUBPIXEL_TOLERANCE: f64 = 0.5;
const ROLL_TOLERANCE: f64 = 0.08;

/// A camera model in luma pixels, `x' = a*x - b*y + tx` and `y' = b*x + a*y + ty`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Similarity {
    /// The scaled cosine of the roll.
    a: f64,
    /// The scaled sine of the roll.
    b: f64,
    /// The shift along x.
    tx: f64,
    /// The shift along y.
    ty: f64,
}

impl Similarity {
    pub(crate) fn identity() -> Self {
        Self::shift(0.0, 0.0)
    }

    pub(crate) fn shift(shift_x: f64, shift_y: f64) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            tx: shift_x,
            ty: shift_y,
        }
    }

    /// A roll about the frame centre.
    pub(crate) fn roll(degrees: f64) -> Self {
        let radians = degrees.to_radians();
        let a = radians.cos();
        let b = radians.sin();
        let centre_x = WIDTH as f64 / 2.0;
        let centre_y = HEIGHT as f64 / 2.0;
        let tx = centre_x - (a * centre_x - b * centre_y);
        let ty = centre_y - (b * centre_x + a * centre_y);

        Self { a, b, tx, ty }
    }

    fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let mapped_x = self.a * x - self.b * y + self.tx;
        let mapped_y = self.b * x + self.a * y + self.ty;

        (mapped_x, mapped_y)
    }

    fn inverse(&self) -> Self {
        let norm = self.a * self.a + self.b * self.b;
        let a = self.a / norm;
        let b = -self.b / norm;
        let tx = -(a * self.tx - b * self.ty);
        let ty = -(b * self.tx + a * self.ty);

        Self { a, b, tx, ty }
    }
}

/// The five words of one ring slot.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fitted {
    /// The scaled cosine of the roll.
    a: f32,
    /// The scaled sine of the roll.
    b: f32,
    /// The shift along x.
    tx: f32,
    /// The shift along y.
    ty: f32,
    /// 1 for an accepted model, 0 for no motion.
    valid: f32,
}

impl Fitted {
    fn as_similarity(&self) -> Similarity {
        Similarity {
            a: self.a as f64,
            b: self.b as f64,
            tx: self.tx as f64,
            ty: self.ty as f64,
        }
    }

    /// Checks the model is accepted and moves the frame corners and centre within `tolerance`
    /// pixels of `expected`.
    fn assert_matches(&self, expected: Similarity, tolerance: f64, label: &str) {
        assert_eq!(
            self.valid, 1.0,
            "{label}: the fit should be accepted, got {self:?}"
        );

        let fitted = self.as_similarity();
        let width = WIDTH as f64;
        let height = HEIGHT as f64;
        let points = [
            (0.0, 0.0),
            (width, 0.0),
            (0.0, height),
            (width, height),
            (width / 2.0, height / 2.0),
        ];
        let worst = points
            .into_iter()
            .map(|(x, y)| {
                let (fitted_x, fitted_y) = fitted.apply(x, y);
                let (expected_x, expected_y) = expected.apply(x, y);
                (fitted_x - expected_x).hypot(fitted_y - expected_y)
            })
            .fold(0.0, f64::max);
        assert!(
            worst < tolerance,
            "{label}: a point lands {worst} px off, {self:?} vs {expected:?}"
        );
    }

    fn assert_identity(&self, label: &str) {
        let expected = Fitted {
            a: 1.0,
            b: 0.0,
            tx: 0.0,
            ty: 0.0,
            valid: 0.0,
        };
        assert_eq!(*self, expected, "{label}");
    }

    /// The model in ring slot `slot` of the ring words `words`.
    fn of_slot(words: &[f32], slot: u32) -> Self {
        let base = (slot * MODEL_WORDS) as usize;

        Fitted {
            a: words[base],
            b: words[base + 1],
            tx: words[base + 2],
            ty: words[base + 3],
            valid: words[base + 4],
        }
    }
}

/// One backend's pair model producer, as the shared producer tests drive it.
pub(crate) trait ProducerBackend {
    /// The backend's producer.
    type Producer;

    /// A producer of [WIDTH] by [HEIGHT] `f32` frames into a ring [RING_DEPTH] slots deep.
    fn new_producer(&self) -> Self::Producer;

    /// Uploads the luma `samples` and pushes them as stream frame `frame`.
    fn push(&self, producer: &mut Self::Producer, samples: &[f32], frame: u32) -> Result<(), anyhow::Error>;

    /// Starts `producer` over.
    fn reset(&self, producer: &mut Self::Producer);

    /// Reads back every word of the model ring of `producer`.
    fn read_models(&self, producer: &Self::Producer) -> Vec<f32>;
}

/// The CubeCL pair model producer on one client.
pub(crate) struct CubeclProducers {
    /// The client every producer runs on.
    pub(crate) client: Client,
}

impl CubeclProducers {
    /// Producers on the test client.
    pub(crate) fn on_test_client() -> Self {
        let client = test_client();

        Self { client }
    }
}

impl ProducerBackend for CubeclProducers {
    type Producer = PairModelProducer;

    fn new_producer(&self) -> PairModelProducer {
        PairModelProducer::new(&self.client, WIDTH, HEIGHT, SampleFormat::F32, RING_DEPTH)
    }

    fn push(
        &self,
        producer: &mut PairModelProducer,
        samples: &[f32],
        frame: u32,
    ) -> Result<(), anyhow::Error> {
        let handle = upload(&self.client, samples);
        let plane = DevicePlane::new(&handle, WIDTH, HEIGHT);

        producer.push(&plane, frame)
    }

    fn reset(&self, producer: &mut PairModelProducer) {
        producer.reset();
    }

    fn read_models(&self, producer: &PairModelProducer) -> Vec<f32> {
        let ring = producer.ring();
        let handle = ring.handle();
        let words = ring.words();
        let read = read_f32(&self.client, handle, words);

        read.expect("read the model ring")
    }
}

/// The model of the pair ending on stream frame `frame`.
fn read_slot<B: ProducerBackend>(backend: &B, producer: &B::Producer, frame: u32) -> Fitted {
    let words = backend.read_models(producer);
    let slot = frame % RING_DEPTH;

    Fitted::of_slot(&words, slot)
}

fn read_ring_slot(client: &Client, ring: &ModelRing, frame: u32) -> Fitted {
    let handle = ring.handle();
    let len = ring.words();
    let words = read_f32(client, handle, len).unwrap();
    let slot = ring.slot(frame);

    Fitted::of_slot(&words, slot)
}

/// How far the producer's refit match reaches unseeded, its coarse reach plus the fine radius.
const REFIT_REACH: u32 = SEARCH_RADIUS * (1 << (REFIT_LEVELS - 1)) + SEARCH_RADIUS;

/// Lattice spacings of the [texture] octaves, in pixels.
const TEXTURE_CELLS: [f64; 2] = [4.0, 11.0];

/// A hashed value between 0.2 and 0.8 at lattice point (`cell_x`, `cell_y`).
fn lattice_value(cell_x: i64, cell_y: i64, seed: u32) -> f64 {
    let column = (cell_x as u32).wrapping_mul(0x8DA6_B343);
    let row = (cell_y as u32).wrapping_mul(0xD816_3841);
    let index = column ^ row;
    let value = hashed_unit(index, seed);

    value as f64
}

fn smoothstep(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

/// Value noise at spacing `cell`, smoothly interpolated between hashed lattice points.
fn value_noise(x: f64, y: f64, cell: f64, seed: u32) -> f64 {
    let scaled_x = x / cell;
    let scaled_y = y / cell;
    let cell_x = scaled_x.floor();
    let cell_y = scaled_y.floor();
    let blend_x = smoothstep(scaled_x - cell_x);
    let blend_y = smoothstep(scaled_y - cell_y);
    let left = cell_x as i64;
    let top = cell_y as i64;

    let top_left = lattice_value(left, top, seed);
    let top_right = lattice_value(left + 1, top, seed);
    let bottom_left = lattice_value(left, top + 1, seed);
    let bottom_right = lattice_value(left + 1, top + 1, seed);
    let upper = top_left + (top_right - top_left) * blend_x;
    let lower = bottom_left + (bottom_right - bottom_left) * blend_x;

    upper + (lower - upper) * blend_y
}

/// A continuous texture with no repeat, so every block has one clear match.
fn texture(x: f64, y: f64) -> f32 {
    texture_layer(x, y, 1)
}

/// The [texture] of layer `seed`, so layers never match each other.
fn texture_layer(x: f64, y: f64, seed: u32) -> f32 {
    let fine = value_noise(x, y, TEXTURE_CELLS[0], seed);
    let coarse = value_noise(x, y, TEXTURE_CELLS[1], seed + 1);
    let value = 0.6 * fine + 0.4 * coarse;

    value as f32
}

/// A `width` by `height` frame of [texture], each pixel sampled where `camera` came from.
fn render(camera: Similarity, width: u32, height: u32) -> Vec<f32> {
    let backward = camera.inverse();
    let mut frame = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let (source_x, source_y) = backward.apply(x as f64, y as f64);
            frame.push(texture(source_x, source_y));
        }
    }

    frame
}

/// A [WIDTH] by [HEIGHT] frame of [texture] under `camera` with grain of `sigma`, seeded by
/// `seed`.
pub(crate) fn grained_render(camera: Similarity, sigma: f32, seed: u32) -> Vec<f32> {
    let clean = render(camera, WIDTH, HEIGHT);

    noisy_field_over(&clean, WIDTH, HEIGHT, sigma, seed)
}

fn push_frame<B: ProducerBackend>(backend: &B, producer: &mut B::Producer, camera: Similarity, frame: u32) {
    let samples = render(camera, WIDTH, HEIGHT);

    backend.push(producer, &samples, frame).unwrap();
}

/// Pushes frames `first..first + count` of a constant `velocity` pan and checks each pair's model.
fn assert_pan_recovered<B: ProducerBackend>(
    backend: &B,
    producer: &mut B::Producer,
    first: u32,
    count: u32,
    velocity: f64,
    tolerance: f64,
) {
    let expected = Similarity::shift(velocity, 0.0);
    let start = Similarity::identity();
    push_frame(backend, producer, start, first);

    for step in 1..count {
        let frame = first + step;
        let offset = velocity * step as f64;
        let camera = Similarity::shift(offset, 0.0);
        push_frame(backend, producer, camera, frame);

        let fitted = read_slot(backend, producer, frame);
        let label = format!("frame {frame} at {velocity} px");
        fitted.assert_matches(expected, tolerance, &label);
    }
}

pub(crate) fn check_a_synthetic_pan_is_recovered_frame_by_frame<B: ProducerBackend>(backend: &B) {
    let reach = REFIT_REACH;
    assert!(30 > reach, "test premise: 30 px lies past the {reach} px reach");

    let mut producer = backend.new_producer();
    assert_pan_recovered(backend, &mut producer, 0, 8, 30.0, PAN_TOLERANCE);
}

#[test]
fn a_synthetic_pan_is_recovered_frame_by_frame() {
    let backend = CubeclProducers::on_test_client();
    check_a_synthetic_pan_is_recovered_frame_by_frame(&backend);
}

pub(crate) fn check_a_46_px_pan_is_recovered_from_frame_0<B: ProducerBackend>(backend: &B) {
    let mut producer = backend.new_producer();

    assert_pan_recovered(backend, &mut producer, 0, 6, 46.0, PAN_TOLERANCE);
}

#[test]
fn a_46_px_pan_is_recovered_from_frame_0() {
    let backend = CubeclProducers::on_test_client();
    check_a_46_px_pan_is_recovered_from_frame_0(&backend);
}

/// How far the camera of frame `frame` has panned, speeding up by 10 px a frame to 70 px a frame.
///
/// Only a search seeded by the pairs before it could follow the top speed, which lies past the
/// unseeded reach.
fn ramp_offset(frame: u32) -> f64 {
    (1..=frame).map(|step| f64::from((10 * step).min(70))).sum()
}

/// Pushes frame `frame` of a grainy ramping pan, numbered `run_frame` in its run.
fn push_ramp_frame<B: ProducerBackend>(backend: &B, producer: &mut B::Producer, frame: u32, run_frame: u32) {
    let offset = ramp_offset(frame);
    let camera = Similarity::shift(offset, 0.0);
    let samples = grained_render(camera, 0.04, frame);

    backend.push(producer, &samples, run_frame).unwrap();
}

pub(crate) fn check_a_pair_fits_the_same_model_in_any_run<B: ProducerBackend>(backend: &B) {
    let restart = 8u32;
    let last = 11u32;

    let mut streamed = backend.new_producer();

    for frame in 0..=last {
        push_ramp_frame(backend, &mut streamed, frame, frame);
    }

    let mut restarted = backend.new_producer();

    for frame in restart..=last {
        push_ramp_frame(backend, &mut restarted, frame, frame - restart);
    }

    for frame in restart + 1..=last {
        let streamed_model = read_slot(backend, &streamed, frame);
        let restarted_model = read_slot(backend, &restarted, frame - restart);
        assert_eq!(
            streamed_model, restarted_model,
            "frame {frame}: a pair's model must not depend on the pairs before it"
        );
    }
}

#[test]
fn a_pair_fits_the_same_model_in_any_run() {
    let backend = CubeclProducers::on_test_client();
    check_a_pair_fits_the_same_model_in_any_run(&backend);
}

pub(crate) fn check_a_fractional_fast_pan_is_recovered_to_the_pixel<B: ProducerBackend>(backend: &B) {
    let mut producer = backend.new_producer();

    assert_pan_recovered(backend, &mut producer, 0, 6, 34.7, SUBPIXEL_TOLERANCE);
}

#[test]
fn a_fractional_fast_pan_is_recovered_to_the_pixel() {
    let backend = CubeclProducers::on_test_client();
    check_a_fractional_fast_pan_is_recovered_to_the_pixel(&backend);
}

pub(crate) fn check_a_fast_pan_after_a_reset_is_recovered<B: ProducerBackend>(backend: &B) {
    let mut producer = backend.new_producer();
    let still = Similarity::identity();
    for frame in 0..4u32 {
        push_frame(backend, &mut producer, still, frame);
    }

    let settled = read_slot(backend, &producer, 3);
    assert_eq!(settled.valid, 0.0, "a still shot fits no motion, got {settled:?}");

    backend.reset(&mut producer);
    assert_pan_recovered(backend, &mut producer, 0, 6, 30.0, PAN_TOLERANCE);
}

#[test]
fn a_fast_pan_after_a_reset_is_recovered() {
    let backend = CubeclProducers::on_test_client();
    check_a_fast_pan_after_a_reset_is_recovered(&backend);
}

pub(crate) fn check_a_cut_from_a_still_shot_into_a_fast_pan_is_recovered<B: ProducerBackend>(backend: &B) {
    let mut producer = backend.new_producer();
    let still = Similarity::identity();
    for frame in 0..3u32 {
        push_frame(backend, &mut producer, still, frame);
    }

    assert_pan_recovered(backend, &mut producer, 3, 5, 30.0, PAN_TOLERANCE);
}

#[test]
fn a_cut_from_a_still_shot_into_a_fast_pan_is_recovered() {
    let backend = CubeclProducers::on_test_client();
    check_a_cut_from_a_still_shot_into_a_fast_pan_is_recovered(&backend);
}

pub(crate) fn check_a_synthetic_roll_is_recovered_with_one_refit<B: ProducerBackend>(backend: &B) {
    let mut producer = backend.new_producer();
    let step = Similarity::roll(3.0);

    for frame in 0..4u32 {
        let degrees = 3.0 * frame as f64;
        let camera = Similarity::roll(degrees);
        push_frame(backend, &mut producer, camera, frame);
        if frame == 0 {
            continue;
        }

        let fitted = read_slot(backend, &producer, frame);
        let label = format!("frame {frame}");
        fitted.assert_matches(step, ROLL_TOLERANCE, &label);
    }
}

#[test]
fn a_synthetic_roll_is_recovered_with_one_refit() {
    let backend = CubeclProducers::on_test_client();
    check_a_synthetic_roll_is_recovered_with_one_refit(&backend);
}

pub(crate) fn check_the_first_frame_and_after_reset_are_identity<B: ProducerBackend>(backend: &B) {
    let mut producer = backend.new_producer();
    let step = Similarity::shift(4.0, 0.0);
    let camera_at = |frame: u32| Similarity::shift(4.0 * frame as f64, 0.0);

    let first_camera = camera_at(0);
    push_frame(backend, &mut producer, first_camera, 0);
    let first = read_slot(backend, &producer, 0);
    first.assert_identity("frame 0");

    for frame in 1..=RING_DEPTH {
        let camera = camera_at(frame);
        push_frame(backend, &mut producer, camera, frame);
    }

    let wrapped = read_slot(backend, &producer, RING_DEPTH);
    wrapped.assert_matches(step, PAN_TOLERANCE, "the frame reusing slot 0");

    backend.reset(&mut producer);
    let restart = RING_DEPTH + 1;
    let restart_camera = camera_at(restart);
    push_frame(backend, &mut producer, restart_camera, restart);
    let after_reset = read_slot(backend, &producer, restart);
    after_reset.assert_identity("the first frame after reset");

    let resumed = restart + 1;
    let resumed_camera = camera_at(resumed);
    push_frame(backend, &mut producer, resumed_camera, resumed);
    let fitted = read_slot(backend, &producer, resumed);
    fitted.assert_matches(step, PAN_TOLERANCE, "the frame after the restart");
}

#[test]
fn the_first_frame_and_after_reset_are_identity() {
    let backend = CubeclProducers::on_test_client();
    check_the_first_frame_and_after_reset_are_identity(&backend);
}

/// The grain every scene frame carries.
const SCENE_GRAIN: f32 = 0.01;

/// The seed of the textured layer that moves on its own in a scene.
const LAYER_SEED: u32 = 5;

/// Pushes frame `frame` of a scene, each pixel given by `sample(frame, x, y)` plus `grain`.
fn push_scene<B: ProducerBackend>(
    backend: &B,
    producer: &mut B::Producer,
    frame: u32,
    grain: f32,
    sample: &impl Fn(u32, f64, f64) -> f32,
) {
    let mut clean = Vec::with_capacity((WIDTH * HEIGHT) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let value = sample(frame, x as f64, y as f64);
            clean.push(value);
        }
    }

    let samples = noisy_field_over(&clean, WIDTH, HEIGHT, grain, frame);

    backend.push(producer, &samples, frame).unwrap();
}

/// Pushes four frames of a scene and checks every pair fits no camera motion.
fn assert_still_camera<B: ProducerBackend>(backend: &B, sample: &impl Fn(u32, f64, f64) -> f32, label: &str) {
    let mut producer = backend.new_producer();

    for frame in 0..4u32 {
        push_scene(backend, &mut producer, frame, SCENE_GRAIN, sample);
        if frame == 0 {
            continue;
        }

        let fitted = read_slot(backend, &producer, frame);
        let pair_label = format!("{label}, frame {frame}");
        fitted.assert_identity(&pair_label);
    }
}

/// Pushes four frames of a scene with `grain` and checks every pair fits `expected`.
fn assert_scene_pan<B: ProducerBackend>(
    backend: &B,
    grain: f32,
    sample: &impl Fn(u32, f64, f64) -> f32,
    expected: Similarity,
    label: &str,
) {
    let mut producer = backend.new_producer();

    for frame in 0..4u32 {
        push_scene(backend, &mut producer, frame, grain, sample);
        if frame == 0 {
            continue;
        }

        let fitted = read_slot(backend, &producer, frame);
        let pair_label = format!("{label}, frame {frame}");
        fitted.assert_matches(expected, SUBPIXEL_TOLERANCE, &pair_label);
    }
}

/// Whether `value` lies between `low` and `high` shares of `extent`.
fn within_share(value: f64, extent: u32, low: f64, high: f64) -> bool {
    let start = low * extent as f64;
    let end = high * extent as f64;

    value >= start && value < end
}

pub(crate) fn check_a_moving_subject_on_a_still_camera_fits_no_motion<B: ProducerBackend>(backend: &B) {
    let scene = |frame: u32, x: f64, y: f64| {
        let subject_x = x - 12.0 * frame as f64;
        let inside_x = within_share(subject_x, WIDTH, 0.2, 0.83);
        let inside_y = within_share(y, HEIGHT, 0.2, 0.83);
        if inside_x && inside_y {
            texture_layer(subject_x, y, LAYER_SEED)
        } else {
            texture(x, y)
        }
    };

    assert_still_camera(backend, &scene, "a subject over 40% of the frame");
}

#[test]
fn a_moving_subject_on_a_still_camera_fits_no_motion() {
    let backend = CubeclProducers::on_test_client();
    check_a_moving_subject_on_a_still_camera_fits_no_motion(&backend);
}

pub(crate) fn check_a_layer_crossing_mid_frame_on_a_still_camera_fits_no_motion<B: ProducerBackend>(
    backend: &B,
) {
    let scene = |frame: u32, x: f64, y: f64| {
        let layer_x = x - 20.0 * frame as f64;
        if within_share(y, HEIGHT, 0.32, 0.68) {
            texture_layer(layer_x, y, LAYER_SEED)
        } else {
            texture(x, y)
        }
    };

    assert_still_camera(backend, &scene, "a full-width layer");
}

#[test]
fn a_layer_crossing_mid_frame_on_a_still_camera_fits_no_motion() {
    let backend = CubeclProducers::on_test_client();
    check_a_layer_crossing_mid_frame_on_a_still_camera_fits_no_motion(&backend);
}

pub(crate) fn check_a_strip_moving_down_mid_frame_on_a_still_camera_fits_no_motion<B: ProducerBackend>(
    backend: &B,
) {
    let scene = |frame: u32, x: f64, y: f64| {
        let strip_y = y - 16.0 * frame as f64;
        if within_share(x, WIDTH, 0.32, 0.68) {
            texture_layer(x, strip_y, LAYER_SEED)
        } else {
            texture(x, y)
        }
    };

    assert_still_camera(backend, &scene, "a full-height strip");
}

#[test]
fn a_strip_moving_down_mid_frame_on_a_still_camera_fits_no_motion() {
    let backend = CubeclProducers::on_test_client();
    check_a_strip_moving_down_mid_frame_on_a_still_camera_fits_no_motion(&backend);
}

pub(crate) fn check_still_low_detail_grey_bands_around_a_moving_layer_fit_no_motion<B: ProducerBackend>(
    backend: &B,
) {
    let scene = |frame: u32, x: f64, y: f64| {
        let layer_x = x - 20.0 * frame as f64;
        if within_share(y, HEIGHT, 0.32, 0.68) {
            texture_layer(layer_x, y, LAYER_SEED)
        } else {
            let detail = texture_layer(x, y, 7) - 0.5;
            0.5 + 0.2 * detail
        }
    };

    assert_still_camera(backend, &scene, "grey bands");
}

#[test]
fn still_low_detail_grey_bands_around_a_moving_layer_fit_no_motion() {
    let backend = CubeclProducers::on_test_client();
    check_still_low_detail_grey_bands_around_a_moving_layer_fit_no_motion(&backend);
}

pub(crate) fn check_a_letterboxed_pan_with_grainy_black_bars_is_recovered<B: ProducerBackend>(backend: &B) {
    let bar_level = 18.0 / 255.0;
    let scene = |frame: u32, x: f64, y: f64| {
        let picture_x = x - 30.0 * frame as f64;
        if within_share(y, HEIGHT, 0.12, 0.88) {
            texture(picture_x, y)
        } else {
            bar_level
        }
    };
    let expected = Similarity::shift(30.0, 0.0);

    assert_scene_pan(backend, SCENE_GRAIN, &scene, expected, "a letterboxed pan");
}

#[test]
fn a_letterboxed_pan_with_grainy_black_bars_is_recovered() {
    let backend = CubeclProducers::on_test_client();
    check_a_letterboxed_pan_with_grainy_black_bars_is_recovered(&backend);
}

/// How much a soft lamp glow centred on the frame lights each pixel on odd frames, up to 0.4.
fn lamp_glow(frame: u32, x: f64, y: f64) -> f32 {
    if frame.is_multiple_of(2) {
        return 0.0;
    }

    let offset_x = x - WIDTH as f64 / 2.0;
    let offset_y = y - HEIGHT as f64 / 2.0;
    let distance_sq = offset_x * offset_x + offset_y * offset_y;
    let falloff = (-distance_sq / (2.0 * 250.0 * 250.0)).exp();

    (0.4 * falloff) as f32
}

pub(crate) fn check_a_pan_under_a_flickering_lamp_is_recovered<B: ProducerBackend>(backend: &B) {
    let scene = |frame: u32, x: f64, y: f64| {
        let picture_x = x - 30.0 * frame as f64;
        let glow = lamp_glow(frame, x, y);
        let lit = texture(picture_x, y) * (1.0 + glow);
        lit + 0.5 * glow
    };
    let expected = Similarity::shift(30.0, 0.0);

    assert_scene_pan(backend, SCENE_GRAIN, &scene, expected, "a flickering pan");
}

#[test]
fn a_pan_under_a_flickering_lamp_is_recovered() {
    let backend = CubeclProducers::on_test_client();
    check_a_pan_under_a_flickering_lamp_is_recovered(&backend);
}

/// The wall has no grain, so its flat blocks match every offset equally and settle on zero.
pub(crate) fn check_a_fast_pan_over_a_flat_wall_with_its_own_foreground_is_recovered<B: ProducerBackend>(
    backend: &B,
) {
    let scene = |frame: u32, x: f64, y: f64| {
        let wall_x = x - 35.0 * frame as f64;
        let foreground_x = x + 10.0 * frame as f64;
        let on_strip = wall_x.rem_euclid(160.0) < 24.0;
        if within_share(y, HEIGHT, 0.6, 0.65) {
            texture_layer(foreground_x, y, LAYER_SEED)
        } else if on_strip {
            texture(wall_x, y)
        } else {
            0.4
        }
    };
    let expected = Similarity::shift(35.0, 0.0);

    assert_scene_pan(backend, 0.0, &scene, expected, "a flat wall pan");
}

#[test]
fn a_fast_pan_over_a_flat_wall_with_its_own_foreground_is_recovered() {
    let backend = CubeclProducers::on_test_client();
    check_a_fast_pan_over_a_flat_wall_with_its_own_foreground_is_recovered(&backend);
}

/// HQ nlmeans with a pinned sigma when `hq`, which follows motion, and fast nlmeans otherwise.
fn temporal_nlmeans(hq: bool, radius: u32) -> NlmeansAlgorithm {
    let mode = if radius == 0 {
        DenoisingMode::Spacial
    } else {
        DenoisingMode::Temporal { radius }
    };
    let options = NlmeansOptions {
        mode,
        ..NlmeansOptions::default()
    };

    if !hq {
        return NlmeansAlgorithm::Fast(options);
    }

    let hq_options = NlmeansHqOptions {
        nlm: options,
        hq: HqParams::with_sigma(4.0 / 255.0),
    };

    NlmeansAlgorithm::Hq(hq_options)
}

fn f32_geometry(width: u32, height: u32) -> Geometry {
    Geometry {
        width,
        height,
        chroma: ChromaLayout::Yuv420,
        input: SampleFormat::F32,
        output: SampleFormat::F32,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

fn default_kernels(_pass: &PassSpec) -> EngineKernels {
    EngineKernels::default()
}

fn models_of(client: &Client, spec: &EngineSpec) -> (Box<dyn Engine>, Option<ModelRing>) {
    let built = spec.build_with_models(client, default_kernels);

    built.expect("the spec builds")
}

/// Every plane of one 4:2:0 frame, luma rendered under `camera` and flat chroma.
fn frame_planes(client: &Client, camera: Similarity) -> Vec<Handle> {
    let luma = render(camera, WIDTH, HEIGHT);
    let chroma_pixels = (WIDTH / 2 * HEIGHT / 2) as usize;
    let chroma = vec![0.5f32; chroma_pixels];
    let luma_handle = upload(client, &luma);
    let u_handle = upload(client, &chroma);
    let v_handle = upload(client, &chroma);

    vec![luma_handle, u_handle, v_handle]
}

fn as_planes(handles: &[Handle]) -> Vec<DevicePlane<'_>> {
    let dims = [(WIDTH, HEIGHT), (WIDTH / 2, HEIGHT / 2), (WIDTH / 2, HEIGHT / 2)];

    handles
        .iter()
        .zip(dims)
        .map(|(handle, (width, height))| DevicePlane::new(handle, width, height))
        .collect()
}

/// Pushes a 4 px pan through `engine`, priming with `context` frames, and emits what it reports.
fn drive_pan(client: &Client, engine: &mut Box<dyn Engine>, context: u32, frames: u32) {
    let geometry = f32_geometry(WIDTH, HEIGHT);
    let output = geometry.empty_planes(client, SampleFormat::F32);
    let output_planes = as_planes(&output);

    for frame in 0..frames {
        let camera = Similarity::shift(4.0 * frame as f64, 0.0);
        let handles = frame_planes(client, camera);
        let planes = as_planes(&handles);
        if frame < context {
            engine.push_context(&planes).unwrap();
            continue;
        }

        let ready = engine.push(&planes).unwrap();
        for _ in 0..ready {
            engine.emit_into(&output_planes).unwrap();
        }
    }
}

#[test]
fn a_chroma_only_engine_still_fits_on_luma() {
    let client = test_client();
    let algorithm = temporal_nlmeans(true, 1);
    let spec = EngineSpec::Nlmeans {
        luma: None,
        chroma: Some(algorithm),
        geometry: f32_geometry(WIDTH, HEIGHT),
    };
    let (mut engine, ring) = models_of(&client, &spec);
    let ring = ring.expect("a chroma pass with motion compensation has a producer");

    drive_pan(&client, &mut engine, 0, 3);

    let step = Similarity::shift(4.0, 0.0);
    for frame in 1..3u32 {
        let fitted = read_ring_slot(&client, &ring, frame);
        let label = format!("frame {frame}");
        fitted.assert_matches(step, PAN_TOLERANCE, &label);
    }
}

#[test]
fn context_pushes_feed_the_producer() {
    let client = test_client();
    let algorithm = temporal_nlmeans(true, 1);
    let spec = EngineSpec::Nlmeans {
        luma: Some(algorithm),
        chroma: None,
        geometry: f32_geometry(WIDTH, HEIGHT),
    };
    let (mut engine, ring) = models_of(&client, &spec);
    let ring = ring.expect("a luma pass with motion compensation has a producer");

    drive_pan(&client, &mut engine, 2, 3);

    let first = read_ring_slot(&client, &ring, 0);
    first.assert_identity("the first context frame");

    let step = Similarity::shift(4.0, 0.0);
    for frame in 1..3u32 {
        let fitted = read_ring_slot(&client, &ring, frame);
        let label = format!("frame {frame}");
        fitted.assert_matches(step, PAN_TOLERANCE, &label);
    }
}

#[test]
fn the_producer_is_absent_when_no_pass_has_motion() {
    let client = test_client();
    let geometry = f32_geometry(64, 48);
    let cases = [
        (temporal_nlmeans(false, 1), false),
        (temporal_nlmeans(true, 0), false),
        (temporal_nlmeans(true, 1), true),
    ];

    for (algorithm, expected) in cases {
        let spec = EngineSpec::Nlmeans {
            luma: Some(algorithm),
            chroma: Some(algorithm),
            geometry,
        };
        let (_engine, ring) = models_of(&client, &spec);
        assert_eq!(ring.is_some(), expected, "{algorithm:?}");
    }

    let nl4d_options = Nl4dOptions {
        temporal_radius: 1,
        ..Nl4dOptions::default()
    };
    let nl4d = EngineSpec::Nl4d {
        luma: None,
        chroma: Some(nl4d_options),
        geometry,
    };
    let (_engine, ring) = models_of(&client, &nl4d);
    assert!(ring.is_some(), "nl4d always tracks motion");
}
