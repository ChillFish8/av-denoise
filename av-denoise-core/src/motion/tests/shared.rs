use super::{MOTION_PARITY_SIZES, hashed_values};
use crate::engine::SampleFormat;
use crate::engine::align::StorageAlign;
use crate::gpu::{WORD_BYTES, aligned_slot_words};
use crate::motion::MODEL_WORDS;
use crate::motion::chroma_map::Subsampling;
use crate::motion::context::{
    MotionCtx,
    confidence_byte_offset,
    mv_field_byte_offset,
    pair_direction_byte_offset,
};
use crate::motion::global::producer::PairModelProducer;
use crate::motion::luma_ring::{LumaMotionRing, RingRole};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::motion::shared::{ModelRing, SharedMotion};
use crate::testing::test_gpu_client;

const ALIGNMENTS: [u64; 6] = [4, 16, 32, 64, 128, 256];
const RADIUS: u32 = 2;
const FRAME: u32 = 3;
const SLOTS: u32 = 2 * RADIUS + 1;
const READING_SLOTS: u32 = 4;
const MAX_VECTOR: i32 = 12;

fn test_ring(align: StorageAlign) -> LumaMotionRing {
    let gpu = test_gpu_client();
    let chroma = fine_motion_ctx(64, 48, 0, align);
    let subsampling = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };

    let ring = LumaMotionRing::new(&gpu, &chroma, RADIUS, subsampling, READING_SLOTS, false, false);
    ring.expect("luma motion ring allocates")
}

fn hashed_vectors(len: usize, seed: u32) -> Vec<i32> {
    let span = (2 * MAX_VECTOR + 1) as f32;

    hashed_values(len, seed)
        .into_iter()
        .map(|value| (value * span) as i32 - MAX_VECTOR)
        .collect()
}

fn hashed_stats(seed: u32) -> Vec<u32> {
    hashed_values(PAIR_STATS_WORDS as usize, seed)
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn check_ctx_alignment(ctx: &MotionCtx, align_bytes: u64) {
    let blocks = ctx.blocks_x * ctx.blocks_y;
    let aligned_words = aligned_slot_words(blocks, align_bytes);
    let expected_conf = u64::from(aligned_words) * WORD_BYTES;
    let mv_bytes = ctx.mv_field_bytes_per_neighbour();
    let pair_bytes = ctx.pair_direction_bytes();

    assert_eq!(ctx.confidence_bytes_per_neighbour(), expected_conf);
    assert_eq!(mv_bytes % align_bytes, 0);
    assert_eq!(mv_bytes % WORD_BYTES, 0);
    assert_eq!(pair_bytes % align_bytes, 0);
    assert_eq!(pair_bytes % WORD_BYTES, 0);

    for index in 0..8 {
        let mv_offset = mv_field_byte_offset(ctx, index);
        let conf_offset = confidence_byte_offset(ctx, index);
        let pair_offset = pair_direction_byte_offset(ctx, index);

        assert_eq!(mv_offset % align_bytes, 0);
        assert_eq!(conf_offset % align_bytes, 0);
        assert_eq!(pair_offset % align_bytes, 0);
    }
}

#[test]
fn motion_ctx_matches_aligned_slot_words_across_alignments() {
    let shapes = [
        (4, 4, 4, 4),
        (16, 8, 96, 64),
        (16, 8, 641, 359),
        (16, 8, 1080, 1080),
        (16, 8, 1920, 1080),
        (8, 4, 3840, 2160),
    ];

    for bytes in ALIGNMENTS {
        let align = StorageAlign::new(bytes);
        assert_eq!(align.bytes(), bytes);

        for (blksize, step, width, height) in shapes {
            let ctx = MotionCtx::new(blksize, step, 4, 2, width, height, align);
            check_ctx_alignment(&ctx, bytes);
        }
    }
}

#[test]
fn motion_ctx_from_gpu_client_alignment_matches_device_property() {
    let gpu = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&gpu);
    let device_align = gpu.properties().storage_offset_alignment;

    assert_eq!(align.bytes(), device_align);

    for (width, height) in MOTION_PARITY_SIZES {
        let ctx = fine_motion_ctx(width, height, 0, align);
        check_ctx_alignment(&ctx, device_align);
    }
}

#[test]
fn gpu_luma_ring_tags_window_and_reading_slots() {
    let gpu = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&gpu);
    let ring = test_ring(align);

    ring.window_slot(FRAME);
    assert!(ring.read_window(FRAME).is_some());
    assert!(ring.read_window(FRAME + SLOTS).is_none());

    ring.reading_slot(FRAME);
    assert!(ring.read_reading(FRAME).is_some());
    assert!(ring.read_reading(FRAME + READING_SLOTS).is_none());

    ring.clear_readings();
    assert!(ring.read_window(FRAME).is_some());
    assert!(ring.read_reading(FRAME).is_none());

    ring.reading_slot(FRAME);
    ring.clear();
    assert!(ring.read_window(FRAME).is_none());
    assert!(ring.read_reading(FRAME).is_none());
}

#[test]
fn gpu_model_ring_and_shared_motion_track_roles_and_reset() {
    let gpu = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&gpu);
    let depth = 5;
    let model_ring = ModelRing::new(&gpu, depth).expect("model ring allocates");

    assert_eq!(model_ring.depth(), depth);
    assert_eq!(model_ring.words(), (depth * MODEL_WORDS) as usize);
    assert_eq!(model_ring.slot(7), 2);

    let initial: Vec<f32> = gpu.read(model_ring.buffer()).expect("model ring reads back");
    let expected_zeroes = vec![0.0_f32; model_ring.words()];
    assert_eq!(initial, expected_zeroes);

    let producer = PairModelProducer::new(&gpu, 64, 48, SampleFormat::U8, depth);
    let producer = producer.expect("pair model producer allocates");
    let models_buffer = producer.models().clone();
    let wrapped = ModelRing::from_buffer(models_buffer, depth);
    assert_eq!(wrapped.words(), model_ring.words());

    let luma_ring = test_ring(align);
    let (luma, chroma) = SharedMotion::pair(wrapped, Some(luma_ring.clone()));

    assert_eq!(luma.ring.depth(), depth);
    assert_eq!(chroma.ring.depth(), depth);
    assert!(!luma.reads_luma_motion());
    assert!(chroma.reads_luma_motion());
    assert!(matches!(luma.luma_motion, Some(RingRole::Writer(_))));
    assert!(matches!(chroma.luma_motion, Some(RingRole::Reader(_))));

    luma_ring.window_slot(FRAME);
    luma_ring.reading_slot(FRAME);
    luma.clear_luma_motion();

    assert!(luma_ring.read_window(FRAME).is_none());
    assert!(luma_ring.read_reading(FRAME).is_none());
}

#[test]
fn gpu_luma_motion_ring_round_trips_window_and_reading_slots() {
    let gpu = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&gpu);
    let subsampling = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };
    let luma_grid = fine_motion_ctx(128, 96, 0, align);
    let chroma_grid = fine_motion_ctx(64, 48, 0, align);
    let neighbours = 2 * RADIUS;

    let ring = LumaMotionRing::new(
        &gpu,
        &chroma_grid,
        RADIUS,
        subsampling,
        READING_SLOTS,
        false,
        false,
    )
    .expect("gpu luma motion ring allocates");

    let window_vectors = hashed_vectors((neighbours * luma_grid.mv_stride()) as usize, 0x515);
    let window_conf = hashed_values((neighbours * luma_grid.conf_stride()) as usize, 0x626);
    let reading_vectors = hashed_vectors(luma_grid.mv_stride() as usize, 0x737);
    let reading_stats = hashed_stats(0x848);

    let gpu_win_vec = gpu
        .upload_read_only(&window_vectors)
        .expect("upload window vectors");
    let gpu_win_conf = gpu
        .upload_read_only(&window_conf)
        .expect("upload window confidence");
    ring.share_window(
        &gpu,
        &gpu_win_vec,
        &gpu_win_conf,
        None,
        &luma_grid,
        FRAME,
        neighbours,
    )
    .expect("share_window runs");

    let gpu_read_vec = gpu
        .upload_read_only(&reading_vectors)
        .expect("upload reading vectors");
    let gpu_read_stats = gpu
        .upload_read_only(&reading_stats)
        .expect("upload reading stats");
    ring.share_reading(&gpu, &gpu_read_vec, &gpu_read_stats, &luma_grid, FRAME)
        .expect("share_reading runs");

    let win_buf = ring.read_window(FRAME).expect("window slot tagged");
    let win_words: Vec<u32> = gpu.read(&win_buf).expect("read window vectors");
    assert_eq!(win_words.len(), (neighbours * chroma_grid.mv_stride()) as usize);

    let conf_buf = ring.confidence_slot(FRAME);
    let conf_words: Vec<f32> = gpu.read(&conf_buf).expect("read window confidence");
    assert_eq!(
        conf_words.len(),
        (neighbours * chroma_grid.conf_stride()) as usize
    );

    let shared = ring.read_reading(FRAME).expect("reading slot tagged");
    let read_stats: Vec<u32> = gpu.read(&shared.pair_stats).expect("read reading stats");
    assert_eq!(read_stats, reading_stats);
}
