use crate::engine::SampleFormat;
use crate::engine::align::StorageAlign;
use crate::gpu::parity::{FieldBound, assert_fma_field_parity, cubecl_client};
use crate::gpu::tests::stream::{FieldKind, FieldLayout, StreamTwin, run_twins};
use crate::gpu::{GpuBuffer, GpuClient};
use crate::motion::global::tests::producer::{
    CubeclProducers,
    HEIGHT,
    ProducerBackend,
    RING_DEPTH,
    Similarity,
    WIDTH,
    check_a_46_px_pan_is_recovered_from_frame_0,
    check_a_cut_from_a_still_shot_into_a_fast_pan_is_recovered,
    check_a_fast_pan_after_a_reset_is_recovered,
    check_a_fast_pan_over_a_flat_wall_with_its_own_foreground_is_recovered,
    check_a_fractional_fast_pan_is_recovered_to_the_pixel,
    check_a_layer_crossing_mid_frame_on_a_still_camera_fits_no_motion,
    check_a_letterboxed_pan_with_grainy_black_bars_is_recovered,
    check_a_moving_subject_on_a_still_camera_fits_no_motion,
    check_a_pair_fits_the_same_model_in_any_run,
    check_a_pan_under_a_flickering_lamp_is_recovered,
    check_a_strip_moving_down_mid_frame_on_a_still_camera_fits_no_motion,
    check_a_synthetic_pan_is_recovered_frame_by_frame,
    check_a_synthetic_roll_is_recovered_with_one_refit,
    check_still_low_detail_grey_bands_around_a_moving_layer_fit_no_motion,
    check_the_first_frame_and_after_reset_are_identity,
    grained_render,
};
use crate::motion::global::{PairModelProducer, ProducerRun, refit_ctx};
use crate::motion::gpu::producer::GpuPairModelProducer;
use crate::motion::{AFFINE_WORDS, FIT_INLIER_CAP, MODEL_WORDS, MotionCtx};
use crate::testing::test_gpu_client;
use crate::tune::gpu::{read_f32, read_i32};

/// The fit state words a fit writes, every word before the padding.
const WRITTEN_STATE_WORDS: usize = 7;

/// The fit state word that holds [FIT_INLIER_CAP] when the gate adopts the prior.
const STATE_SCALE_LIMIT: usize = 6;

/// The model word that is 1 for an accepted model.
const MODEL_VALID: usize = 4;

/// The pushes of the stream parity test.
const STREAM_FRAMES: usize = 40;

/// The pushes the stream parity test starts a new stream on.
///
/// The last stream holds three frames, a run shorter than the ring.
const RESET_PUSHES: [usize; 2] = [17, 37];

/// The push that takes the frame of the push before it again.
const REPEAT_PUSH: usize = 6;

/// The push whose frame number skips one, so the producer starts a new run.
const SKIP_PUSH: usize = 11;

/// The first push of the roll in the second stream.
const ROLL_PUSH: usize = 23;

/// The first push after the scene cut of the stream parity test.
const CUT_PUSH: usize = 29;

/// How far the camera pans per frame in the first stream and after the cut, in pixels.
const STREAM_PAN: f64 = 30.0;

/// How far the camera of the last stream pans per frame, in pixels.
const SHORT_RUN_PAN: f64 = 46.0;

/// How far the camera rolls per frame in the second stream, in degrees.
const STREAM_ROLL: f64 = 2.0;

/// How far along x the second scene sits from the first on the texture, in pixels.
const ELSEWHERE_X: f64 = 5000.0;

/// How far along y the second scene sits from the first on the texture, in pixels.
const ELSEWHERE_Y: f64 = -3000.0;

/// The grain every stream frame carries.
const STREAM_GRAIN: f32 = 0.01;

/// The grain seed of the first stream frame, each push seeding one more.
const STREAM_SEED: u32 = 1400;

/// How far a rotation term may drift from CubeCL.
///
/// The largest drift seen is 7.7e-11, all on values near zero. Roll values match exactly.
const ROTATION_BOUND: FieldBound = FieldBound::with_floor(0.0, 3.1e-10);

/// How far a model or prediction `tx` may drift from CubeCL, in pixels.
///
/// The drift does not grow with the shift. The largest seen is 3.05e-5 px, at shifts from 9.7 to
/// 35 px.
const TX_BOUND: FieldBound = FieldBound::with_floor(0.0, 1.2e-4);

/// How far a model or prediction `ty` may drift from CubeCL, in pixels.
///
/// The drift does not grow with the shift. The largest seen is 1.5e-5 px.
const TY_BOUND: FieldBound = FieldBound::with_floor(0.0, 6.0e-5);

/// How far the fit reference's `tx` may drift from CubeCL over the stream, in pixels.
///
/// The largest drift seen is 1.9e-6 px.
const REFERENCE_SHIFT_BOUND: FieldBound = FieldBound::with_floor(1.0e-6, 8.0e-6);

/// How far each model word may drift from CubeCL, `a`, `b`, `tx`, `ty`, then `valid`.
const MODEL_BOUNDS: [FieldBound; 5] = [
    FieldBound::EXACT,
    ROTATION_BOUND,
    TX_BOUND,
    TY_BOUND,
    FieldBound::EXACT,
];

/// How far each prediction word may drift from CubeCL, `m00, m01, m10, m11, tx, ty`.
const PREDICTION_BOUNDS: [FieldBound; 6] = [
    FieldBound::EXACT,
    ROTATION_BOUND,
    ROTATION_BOUND,
    FieldBound::EXACT,
    TX_BOUND,
    TY_BOUND,
];

/// How far each fit state word may drift from CubeCL, the SAD scale, the reference's `valid`,
/// `a`, `b`, `tx` and `ty`, then the scale limit.
const STATE_BOUNDS: [FieldBound; WRITTEN_STATE_WORDS] = [
    FieldBound::EXACT,
    FieldBound::EXACT,
    FieldBound::EXACT,
    ROTATION_BOUND,
    REFERENCE_SHIFT_BOUND,
    FieldBound::EXACT,
    FieldBound::EXACT,
];

/// The names of every field a producer twin reads back.
const PRODUCER_FIELDS: [&str; 7] = [
    "models",
    "predictions",
    "vectors",
    "winning SADs",
    "window SADs",
    "block means",
    "fit state",
];

/// The rust-gpu pair model producer on one client.
struct RustGpuProducers {
    /// The client every producer runs on.
    client: GpuClient,
}

impl RustGpuProducers {
    /// Producers on the test client.
    fn on_test_client() -> Self {
        let client = test_gpu_client();

        Self { client }
    }

    fn read_words(&self, buffer: &GpuBuffer) -> Vec<f32> {
        let read = self.client.read(buffer);

        read.expect("read a producer buffer")
    }
}

impl ProducerBackend for RustGpuProducers {
    type Producer = GpuPairModelProducer;

    fn new_producer(&self) -> GpuPairModelProducer {
        let built = GpuPairModelProducer::new(&self.client, WIDTH, HEIGHT, SampleFormat::F32, RING_DEPTH);

        built.expect("the producer builds")
    }

    fn push(
        &self,
        producer: &mut GpuPairModelProducer,
        samples: &[f32],
        frame: u32,
    ) -> Result<(), anyhow::Error> {
        let plane = self.client.upload_read_only(samples)?;
        producer.push(&self.client, &plane, frame)?;

        Ok(())
    }

    fn reset(&self, producer: &mut GpuPairModelProducer) {
        producer.reset();
    }

    fn read_models(&self, producer: &GpuPairModelProducer) -> Vec<f32> {
        let models = producer.models();

        self.read_words(models)
    }
}

/// A CubeCL and a rust-gpu producer, pushed side by side.
struct ParityProducer {
    /// The CubeCL producer.
    cubecl: PairModelProducer,
    /// The rust-gpu producer.
    rust_gpu: GpuPairModelProducer,
}

/// Both backends at once, each model ring read back checked against CubeCL's.
struct ParityProducers {
    /// The CubeCL backend, whose words the checks see.
    cubecl: CubeclProducers,
    /// The rust-gpu backend.
    rust_gpu: RustGpuProducers,
}

impl ParityProducers {
    /// Both backends on the test device.
    fn on_test_clients() -> Self {
        let cubecl = CubeclProducers {
            client: cubecl_client(),
        };
        let rust_gpu = RustGpuProducers::on_test_client();

        Self { cubecl, rust_gpu }
    }
}

impl ProducerBackend for ParityProducers {
    type Producer = ParityProducer;

    fn new_producer(&self) -> ParityProducer {
        let cubecl = self.cubecl.new_producer();
        let rust_gpu = self.rust_gpu.new_producer();

        ParityProducer { cubecl, rust_gpu }
    }

    fn push(&self, producer: &mut ParityProducer, samples: &[f32], frame: u32) -> Result<(), anyhow::Error> {
        self.cubecl.push(&mut producer.cubecl, samples, frame)?;

        self.rust_gpu.push(&mut producer.rust_gpu, samples, frame)
    }

    fn reset(&self, producer: &mut ParityProducer) {
        self.cubecl.reset(&mut producer.cubecl);
        self.rust_gpu.reset(&mut producer.rust_gpu);
    }

    /// The CubeCL ring, once the rust-gpu ring is checked within [MODEL_BOUNDS] of it.
    fn read_models(&self, producer: &ParityProducer) -> Vec<f32> {
        let expected = self.cubecl.read_models(&producer.cubecl);
        let got = self.rust_gpu.read_models(&producer.rust_gpu);
        let api = self.rust_gpu.client.api();
        assert_fma_field_parity(api, "models", &expected, &got, &MODEL_BOUNDS);

        expected
    }
}

/// The words a producer leaves from the last pair it fitted.
struct PairWords {
    /// The prediction the refit match searched around, [AFFINE_WORDS] words.
    predictions: Vec<f32>,
    /// The refit match's vectors, two per block, as bits.
    vectors: Vec<u32>,
    /// Each block's winning SAD, then each block's window mean SAD, then each block's mean.
    sads: Vec<f32>,
    /// The fit state words the last fit wrote.
    state: Vec<f32>,
}

/// The refit block grid of a [WIDTH] by [HEIGHT] frame.
fn refit_grid(align: StorageAlign) -> MotionCtx {
    refit_ctx(WIDTH, HEIGHT, align)
}

/// The three runs of block words in a SAD buffer of `words`, each one `conf_stride` apart.
fn dense_sads(words: &[f32], blocks: usize, conf_stride: usize) -> Vec<f32> {
    let mut sads = Vec::with_capacity(3 * blocks);
    for run in 0..3 {
        let start = run * conf_stride;
        let end = start + blocks;
        sads.extend_from_slice(&words[start..end]);
    }

    sads
}

/// A backend whose producers expose the words of the last pair they fitted.
trait PairReadback: ProducerBackend {
    /// Reads back the words `producer` left from the last pair it fitted.
    fn read_pair(&self, producer: &Self::Producer) -> PairWords;
}

impl PairReadback for CubeclProducers {
    fn read_pair(&self, producer: &PairModelProducer) -> PairWords {
        let client = &self.client;
        let align = StorageAlign::from_client(client);
        let ctx = refit_grid(align);
        let blocks = (ctx.blocks_x * ctx.blocks_y) as usize;
        let conf_stride = ctx.conf_stride() as usize;
        let sad_words = 2 * conf_stride + blocks;

        let predictions_handle = producer.predictions();
        let field_handle = producer.field();
        let sad_handle = producer.sad();
        let state_handle = producer.fit_state();

        let predictions = read_f32(client, predictions_handle, AFFINE_WORDS as usize);
        let vectors = read_i32(client, field_handle, 2 * blocks);
        let sads = read_f32(client, sad_handle, sad_words);
        let state = read_f32(client, state_handle, WRITTEN_STATE_WORDS);

        let vectors = vectors.expect("read the vectors");
        let vector_bits = vectors.iter().map(|word| *word as u32).collect();
        let sads = sads.expect("read the SADs");
        let dense = dense_sads(&sads, blocks, conf_stride);

        PairWords {
            predictions: predictions.expect("read the predictions"),
            vectors: vector_bits,
            sads: dense,
            state: state.expect("read the fit state"),
        }
    }
}

impl PairReadback for RustGpuProducers {
    fn read_pair(&self, producer: &GpuPairModelProducer) -> PairWords {
        let alignment = self.client.properties().storage_offset_alignment;
        let align = StorageAlign::new(alignment);
        let ctx = refit_grid(align);
        let blocks = (ctx.blocks_x * ctx.blocks_y) as usize;
        let conf_stride = ctx.conf_stride() as usize;

        let predictions_buffer = producer.predictions();
        let field_buffer = producer.field();
        let sad_buffer = producer.sad();
        let state_buffer = producer.fit_state();

        let predictions = self.read_words(predictions_buffer);
        let vectors = self.client.read::<u32>(field_buffer);
        let vectors = vectors.expect("read the vectors");
        let sads = self.read_words(sad_buffer);
        let dense = dense_sads(&sads, blocks, conf_stride);
        let state = self.read_words(state_buffer);

        PairWords {
            predictions: predictions[..AFFINE_WORDS as usize].to_vec(),
            vectors: vectors[..2 * blocks].to_vec(),
            sads: dense,
            state: state[..WRITTEN_STATE_WORDS].to_vec(),
        }
    }
}

/// One backend's producer, pushed frame by frame with the stream frame numbers of a schedule.
struct ProducerTwin<'a, B: PairReadback> {
    /// The backend the producer runs on.
    backend: &'a B,
    /// The backend's producer.
    producer: B::Producer,
    /// The stream frame number of every push.
    numbers: &'a [u32],
    /// The words of every field past the models.
    pair_words: usize,
    /// The pushes so far, across every reset.
    pushes: usize,
    /// The run the producer is in, as the producer tracks it.
    run: Option<ProducerRun>,
    /// Whether the producer has fitted any pair yet.
    fitted: bool,
    /// The pushes that started a run.
    run_starts: Vec<usize>,
    /// The `valid` word of the pair each push fitted, run starts left out.
    valid: Vec<FittedPair>,
    /// The pushes whose last fit adopted the prior.
    adopted: Vec<usize>,
    /// The model words after every push.
    models: Vec<Vec<f32>>,
}

impl<'a, B: PairReadback> ProducerTwin<'a, B> {
    /// A twin pushing the frame numbers `numbers` and reading back the fields `fields`.
    fn new(backend: &'a B, numbers: &'a [u32], fields: &[FieldLayout]) -> Self {
        let producer = backend.new_producer();
        let pair_fields = &fields[1..];
        let pair_words = pair_fields.iter().map(|field| field.words).sum();

        Self {
            backend,
            producer,
            numbers,
            pair_words,
            pushes: 0,
            run: None,
            fitted: false,
            run_starts: Vec::new(),
            valid: Vec::new(),
            adopted: Vec::new(),
            models: Vec::new(),
        }
    }

    /// Follows the producer's run through a push of stream frame `frame`, and returns whether the
    /// push starts a new run.
    fn starts_run(&mut self, frame: u32) -> bool {
        let run = self.run.filter(|run| run.continues_to(frame));
        let Some(run) = run else {
            self.run = Some(ProducerRun::start(frame));
            return true;
        };

        self.run = Some(run.to(frame));

        false
    }
}

/// The `valid` word of the pair one push fitted.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FittedPair {
    /// The push that fitted the pair.
    push: usize,
    /// 1 for an accepted model, 0 for no motion.
    valid: f32,
}

/// The words of a ring slot holding identity with `valid` at 0.
const IDENTITY_MODEL: [f32; MODEL_WORDS as usize] = [1.0, 0.0, 0.0, 0.0, 0.0];

impl<B: PairReadback> StreamTwin for ProducerTwin<'_, B> {
    fn push(&mut self, frame: &[f32]) -> Result<(), anyhow::Error> {
        let push = self.pushes;
        let number = self.numbers[push];
        self.backend.push(&mut self.producer, frame, number)?;

        let starts = self.starts_run(number);
        let models = self.backend.read_models(&self.producer);
        let slot = number % RING_DEPTH;
        let slot_start = (slot * MODEL_WORDS) as usize;
        let slot_end = slot_start + MODEL_WORDS as usize;
        let valid = models[slot_start + MODEL_VALID];
        if starts {
            let slot_words = &models[slot_start..slot_end];
            assert_eq!(
                slot_words, IDENTITY_MODEL,
                "push {push}: a run start writes identity"
            );
            self.run_starts.push(push);
        } else {
            self.fitted = true;
            let pair = FittedPair { push, valid };
            self.valid.push(pair);

            let pair = self.backend.read_pair(&self.producer);
            let adopted = pair.state[STATE_SCALE_LIMIT] == FIT_INLIER_CAP;
            if adopted {
                self.adopted.push(push);
            }
        }

        self.models.push(models);
        self.pushes += 1;

        Ok(())
    }

    fn reset(&mut self) {
        self.backend.reset(&mut self.producer);
        self.run = None;
    }

    /// Every field of [PRODUCER_FIELDS] in turn, the pair's words read as zeros before any fit.
    fn read(&self) -> Vec<u32> {
        let models = self.backend.read_models(&self.producer);
        let mut words: Vec<u32> = models.iter().map(|value| value.to_bits()).collect();

        if !self.fitted {
            let total = words.len() + self.pair_words;
            words.resize(total, 0);
            return words;
        }

        let pair = self.backend.read_pair(&self.producer);
        let prediction_bits = pair.predictions.iter().map(|value| value.to_bits());
        let sad_bits = pair.sads.iter().map(|value| value.to_bits());
        let state_bits = pair.state.iter().map(|value| value.to_bits());

        words.extend(prediction_bits);
        words.extend(pair.vectors);
        words.extend(sad_bits);
        words.extend(state_bits);

        words
    }
}

/// The layout of every word a producer twin reads back after a push, over a refit grid of
/// `blocks` blocks.
fn producer_fields(blocks: usize) -> Vec<FieldLayout> {
    let [models, predictions, vectors, winning, window, means, state] = PRODUCER_FIELDS;

    vec![
        FieldLayout {
            name: models,
            words: (RING_DEPTH * MODEL_WORDS) as usize,
            kind: FieldKind::FmaFloats(&MODEL_BOUNDS),
        },
        FieldLayout {
            name: predictions,
            words: AFFINE_WORDS as usize,
            kind: FieldKind::FmaFloats(&PREDICTION_BOUNDS),
        },
        FieldLayout {
            name: vectors,
            words: 2 * blocks,
            kind: FieldKind::Bits,
        },
        FieldLayout {
            name: winning,
            words: blocks,
            kind: FieldKind::Floats(1),
        },
        FieldLayout {
            name: window,
            words: blocks,
            kind: FieldKind::Floats(1),
        },
        FieldLayout {
            name: means,
            words: blocks,
            kind: FieldKind::Floats(1),
        },
        FieldLayout {
            name: state,
            words: WRITTEN_STATE_WORDS,
            kind: FieldKind::FmaFloats(&STATE_BOUNDS),
        },
    ]
}

/// One push of the stream, its frame number and the camera it is rendered under.
struct StreamPush {
    /// The stream frame number the push carries.
    number: u32,
    /// The camera the frame is rendered under.
    camera: Similarity,
}

/// The frame number and camera of push `push`.
///
/// The first stream pans, takes one frame twice and skips one frame number. The second holds
/// still, then rolls, then cuts to another part of the texture and pans there. The last stream
/// pans fast for three frames.
fn stream_push(push: usize) -> StreamPush {
    let [second_stream, last_stream] = RESET_PUSHES;

    if push >= last_stream {
        let number = (push - last_stream) as u32;
        let offset = SHORT_RUN_PAN * f64::from(number);
        let camera = Similarity::shift(offset, 0.0);
        return StreamPush { number, camera };
    }

    if push >= CUT_PUSH {
        let number = (push - second_stream) as u32;
        let steps = (push - CUT_PUSH) as f64;
        let offset_x = ELSEWHERE_X + STREAM_PAN * steps;
        let camera = Similarity::shift(offset_x, ELSEWHERE_Y);
        return StreamPush { number, camera };
    }

    if push >= ROLL_PUSH {
        let number = (push - second_stream) as u32;
        let steps = (push + 1 - ROLL_PUSH) as f64;
        let camera = Similarity::roll(STREAM_ROLL * steps);
        return StreamPush { number, camera };
    }

    if push >= second_stream {
        let number = (push - second_stream) as u32;
        let camera = Similarity::identity();
        return StreamPush { number, camera };
    }

    let repeated = usize::from(push >= REPEAT_PUSH);
    let skipped = u32::from(push >= SKIP_PUSH);
    let frame = (push - repeated) as u32;
    let number = frame + skipped;
    let offset = STREAM_PAN * f64::from(frame);
    let camera = Similarity::shift(offset, 0.0);

    StreamPush { number, camera }
}

/// The frame numbers and samples of every push of the stream.
struct Stream {
    /// The stream frame number of every push.
    numbers: Vec<u32>,
    /// The luma samples of every push.
    frames: Vec<Vec<f32>>,
}

/// The frame number and samples of every push of the stream.
///
/// The repeated push takes the very samples of the push before it.
fn stream_frames() -> Stream {
    let mut numbers = Vec::with_capacity(STREAM_FRAMES);
    let mut frames: Vec<Vec<f32>> = Vec::with_capacity(STREAM_FRAMES);
    for push in 0..STREAM_FRAMES {
        let stream_push = stream_push(push);
        numbers.push(stream_push.number);

        if push == REPEAT_PUSH {
            let previous = frames[push - 1].clone();
            frames.push(previous);
            continue;
        }

        let seed = STREAM_SEED + push as u32;
        let samples = grained_render(stream_push.camera, STREAM_GRAIN, seed);
        frames.push(samples);
    }

    Stream { numbers, frames }
}

const _: () = assert!(
    STREAM_FRAMES - RESET_PUSHES[1] < RING_DEPTH as usize,
    "test premise: the last run holds fewer frames than the ring"
);

#[test]
fn producer_stream_matches_cubecl() {
    let cubecl = CubeclProducers {
        client: cubecl_client(),
    };
    let rust_gpu = RustGpuProducers::on_test_client();
    let alignment = rust_gpu.client.properties().storage_offset_alignment;
    let align = StorageAlign::new(alignment);
    let ctx = refit_grid(align);
    let blocks = (ctx.blocks_x * ctx.blocks_y) as usize;
    let fields = producer_fields(blocks);
    let stream = stream_frames();
    let mut cubecl_twin = ProducerTwin::new(&cubecl, &stream.numbers, &fields);
    let mut rust_gpu_twin = ProducerTwin::new(&rust_gpu, &stream.numbers, &fields);
    let api = rust_gpu.client.api();

    run_twins(
        api,
        &mut cubecl_twin,
        &mut rust_gpu_twin,
        &stream.frames,
        &RESET_PUSHES,
        &fields,
    );

    let [second_stream, last_stream] = RESET_PUSHES;
    let expected_starts = vec![0, SKIP_PUSH, second_stream, last_stream];
    assert_eq!(
        cubecl_twin.run_starts, expected_starts,
        "runs start on the first push, the skip and each reset"
    );

    for twin_models in [&cubecl_twin.models, &rust_gpu_twin.models] {
        let repeated_models = &twin_models[REPEAT_PUSH];
        let original_models = &twin_models[REPEAT_PUSH - 1];
        assert_eq!(
            repeated_models, original_models,
            "a frame taken again fits the same model"
        );
    }

    let accepted = cubecl_twin.valid.iter().filter(|pair| pair.valid == 1.0).count();
    let rejected = cubecl_twin.valid.iter().filter(|pair| pair.valid == 0.0).count();
    assert!(accepted > 0, "the stream fits an accepted model");
    assert!(rejected > 0, "the stream fits a pair with no motion");
    assert_eq!(
        rust_gpu_twin.valid, cubecl_twin.valid,
        "both producers accept the same pairs"
    );

    let cut_pair = cubecl_twin.valid.iter().find(|pair| pair.push == CUT_PUSH);
    let rejected_cut = FittedPair {
        push: CUT_PUSH,
        valid: 0.0,
    };
    assert_eq!(
        cut_pair,
        Some(&rejected_cut),
        "the pair across the cut fits no motion"
    );

    let fitted = cubecl_twin.valid.len();
    let adopted = cubecl_twin.adopted.len();
    assert!(adopted > 0, "the gate adopts a prior");
    assert!(adopted < fitted, "the gate turns down a prior");
    assert_eq!(
        rust_gpu_twin.adopted, cubecl_twin.adopted,
        "both producers adopt the prior on the same pushes"
    );
}

#[test]
fn a_synthetic_pan_is_recovered_frame_by_frame_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_synthetic_pan_is_recovered_frame_by_frame(&backend);
}

#[test]
fn a_46_px_pan_is_recovered_from_frame_0_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_46_px_pan_is_recovered_from_frame_0(&backend);
}

#[test]
fn a_pair_fits_the_same_model_in_any_run_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_pair_fits_the_same_model_in_any_run(&backend);
}

#[test]
fn a_fractional_fast_pan_is_recovered_to_the_pixel_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_fractional_fast_pan_is_recovered_to_the_pixel(&backend);
}

#[test]
fn a_fast_pan_after_a_reset_is_recovered_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_fast_pan_after_a_reset_is_recovered(&backend);
}

#[test]
fn a_cut_from_a_still_shot_into_a_fast_pan_is_recovered_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_cut_from_a_still_shot_into_a_fast_pan_is_recovered(&backend);
}

#[test]
fn a_synthetic_roll_is_recovered_with_one_refit_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_synthetic_roll_is_recovered_with_one_refit(&backend);
}

#[test]
fn the_first_frame_and_after_reset_are_identity_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_the_first_frame_and_after_reset_are_identity(&backend);
}

#[test]
fn a_moving_subject_on_a_still_camera_fits_no_motion_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_moving_subject_on_a_still_camera_fits_no_motion(&backend);
}

#[test]
fn a_layer_crossing_mid_frame_on_a_still_camera_fits_no_motion_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_layer_crossing_mid_frame_on_a_still_camera_fits_no_motion(&backend);
}

#[test]
fn a_strip_moving_down_mid_frame_on_a_still_camera_fits_no_motion_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_strip_moving_down_mid_frame_on_a_still_camera_fits_no_motion(&backend);
}

#[test]
fn still_low_detail_grey_bands_around_a_moving_layer_fit_no_motion_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_still_low_detail_grey_bands_around_a_moving_layer_fit_no_motion(&backend);
}

#[test]
fn a_letterboxed_pan_with_grainy_black_bars_is_recovered_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_letterboxed_pan_with_grainy_black_bars_is_recovered(&backend);
}

#[test]
fn a_pan_under_a_flickering_lamp_is_recovered_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_pan_under_a_flickering_lamp_is_recovered(&backend);
}

#[test]
fn a_fast_pan_over_a_flat_wall_with_its_own_foreground_is_recovered_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_fast_pan_over_a_flat_wall_with_its_own_foreground_is_recovered(&backend);
}

#[test]
fn a_synthetic_pan_is_recovered_frame_by_frame_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_a_synthetic_pan_is_recovered_frame_by_frame(&backend);
}

#[test]
fn a_46_px_pan_is_recovered_from_frame_0_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_a_46_px_pan_is_recovered_from_frame_0(&backend);
}

#[test]
fn a_pair_fits_the_same_model_in_any_run_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_a_pair_fits_the_same_model_in_any_run(&backend);
}

#[test]
fn a_fractional_fast_pan_is_recovered_to_the_pixel_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_a_fractional_fast_pan_is_recovered_to_the_pixel(&backend);
}

#[test]
fn a_fast_pan_after_a_reset_is_recovered_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_a_fast_pan_after_a_reset_is_recovered(&backend);
}

#[test]
fn a_cut_from_a_still_shot_into_a_fast_pan_is_recovered_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_a_cut_from_a_still_shot_into_a_fast_pan_is_recovered(&backend);
}

#[test]
fn a_synthetic_roll_is_recovered_with_one_refit_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_a_synthetic_roll_is_recovered_with_one_refit(&backend);
}

#[test]
fn the_first_frame_and_after_reset_are_identity_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_the_first_frame_and_after_reset_are_identity(&backend);
}

#[test]
fn a_moving_subject_on_a_still_camera_fits_no_motion_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_a_moving_subject_on_a_still_camera_fits_no_motion(&backend);
}

#[test]
fn a_layer_crossing_mid_frame_on_a_still_camera_fits_no_motion_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_a_layer_crossing_mid_frame_on_a_still_camera_fits_no_motion(&backend);
}

#[test]
fn a_strip_moving_down_mid_frame_on_a_still_camera_fits_no_motion_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_a_strip_moving_down_mid_frame_on_a_still_camera_fits_no_motion(&backend);
}

#[test]
fn still_low_detail_grey_bands_around_a_moving_layer_fit_no_motion_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_still_low_detail_grey_bands_around_a_moving_layer_fit_no_motion(&backend);
}

#[test]
fn a_letterboxed_pan_with_grainy_black_bars_is_recovered_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_a_letterboxed_pan_with_grainy_black_bars_is_recovered(&backend);
}

#[test]
fn a_pan_under_a_flickering_lamp_is_recovered_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_a_pan_under_a_flickering_lamp_is_recovered(&backend);
}

#[test]
fn a_fast_pan_over_a_flat_wall_with_its_own_foreground_is_recovered_matches_cubecl() {
    let backend = ParityProducers::on_test_clients();
    check_a_fast_pan_over_a_flat_wall_with_its_own_foreground_is_recovered(&backend);
}
