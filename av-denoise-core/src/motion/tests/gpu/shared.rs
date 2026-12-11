use cubecl::prelude::*;

use super::{MOTION_PARITY_SIZES, hashed_values, shared_align};
use crate::engine::align::StorageAlign;
use crate::engine::{SampleFormat, copy_words_into};
use crate::gpu::WORD_BYTES;
use crate::gpu::parity::{assert_bits_eq, assert_same_bits, cubecl_client, read_cubecl, read_cubecl_u32};
use crate::motion::chroma_map::{
    ConfidencePlanes,
    FieldLayout,
    Subsampling,
    map_luma_confidence as cubecl_map_luma_confidence,
    map_luma_fields as cubecl_map_luma_fields,
};
use crate::motion::context::{
    MotionCtx,
    confidence_byte_offset,
    mv_field_byte_offset,
    pair_direction_byte_offset,
};
use crate::motion::gpu::luma_ring::{GpuLumaMotionRing, GpuRingRole};
use crate::motion::gpu::producer::GpuPairModelProducer;
use crate::motion::gpu::shared::{GpuModelRing, GpuSharedMotion};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::motion::{LumaMotionRing, MODEL_WORDS};
use crate::nlmeans::gpu::window::aligned_slot_words;
use crate::testing::test_gpu_client;
use crate::tune::tests::fixtures::upload;

const ALIGNMENTS: [u64; 6] = [4, 16, 32, 64, 128, 256];
const RADIUS: u32 = 2;
const FRAME: u32 = 3;
const SLOTS: u32 = 2 * RADIUS + 1;
const READING_SLOTS: u32 = 4;
const MAX_VECTOR: i32 = 12;

const SUBSAMPLINGS: [Subsampling; 3] = [
    Subsampling {
        shift_x: 0,
        shift_y: 0,
    },
    Subsampling {
        shift_x: 1,
        shift_y: 0,
    },
    Subsampling {
        shift_x: 1,
        shift_y: 1,
    },
];

fn test_ring(align: StorageAlign) -> GpuLumaMotionRing {
    let gpu = test_gpu_client();
    let chroma = fine_motion_ctx(64, 48, 0, align);
    let subsampling = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };

    let ring = GpuLumaMotionRing::new(&gpu, &chroma, RADIUS, subsampling, READING_SLOTS);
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

fn assert_strided_u32_eq(
    label: &str,
    expected: &[u32],
    got: &[u32],
    fields: u32,
    stride: u32,
    active_words: usize,
) {
    for field in 0..fields {
        let start = (field * stride) as usize;
        let end = start + active_words;
        let field_label = format!("{label} field {field}");
        assert_bits_eq(&field_label, &expected[start..end], &got[start..end]);
    }
}

fn assert_strided_f32_eq(
    label: &str,
    expected: &[f32],
    got: &[f32],
    fields: u32,
    stride: u32,
    active_words: usize,
) {
    for field in 0..fields {
        let start = (field * stride) as usize;
        let end = start + active_words;
        let field_label = format!("{label} field {field}");
        assert_same_bits(&field_label, &expected[start..end], &got[start..end]);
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
    let model_ring = GpuModelRing::new(&gpu, depth).expect("model ring allocates");

    assert_eq!(model_ring.depth(), depth);
    assert_eq!(model_ring.words(), (depth * MODEL_WORDS) as usize);
    assert_eq!(model_ring.slot(7), 2);

    let initial: Vec<f32> = gpu.read(model_ring.buffer()).expect("model ring reads back");
    let expected_zeroes = vec![0.0_f32; model_ring.words()];
    assert_eq!(initial, expected_zeroes);

    let producer = GpuPairModelProducer::new(&gpu, 64, 48, SampleFormat::U8, depth);
    let producer = producer.expect("pair model producer allocates");
    let models_buffer = producer.models().clone();
    let wrapped = GpuModelRing::from_buffer(models_buffer, depth);
    assert_eq!(wrapped.words(), model_ring.words());

    let luma_ring = test_ring(align);
    let (luma, chroma) = GpuSharedMotion::pair(wrapped, Some(luma_ring.clone()));

    assert_eq!(luma.ring.depth(), depth);
    assert_eq!(chroma.ring.depth(), depth);
    assert!(!luma.reads_luma_motion());
    assert!(chroma.reads_luma_motion());
    assert!(matches!(luma.luma_motion, Some(GpuRingRole::Writer(_))));
    assert!(matches!(chroma.luma_motion, Some(GpuRingRole::Reader(_))));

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

    let ring = GpuLumaMotionRing::new(&gpu, &chroma_grid, RADIUS, subsampling, READING_SLOTS)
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
    ring.share_window(&gpu, &gpu_win_vec, &gpu_win_conf, &luma_grid, FRAME, neighbours)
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

#[test]
fn gpu_luma_motion_ring_matches_cubecl_luma_to_chroma_sharing() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let align = shared_align(&cubecl, &gpu);
    let neighbours = 2 * RADIUS;

    for (width, height) in MOTION_PARITY_SIZES {
        for subsampling in SUBSAMPLINGS {
            let chroma_width = width.div_ceil(1 << subsampling.shift_x);
            let chroma_height = height.div_ceil(1 << subsampling.shift_y);
            let luma_grid = fine_motion_ctx(width, height, 0, align);
            let chroma_grid = fine_motion_ctx(chroma_width, chroma_height, 0, align);

            let cubecl_ring = LumaMotionRing::new(&cubecl, &chroma_grid, RADIUS, subsampling, READING_SLOTS);
            let gpu_ring = GpuLumaMotionRing::new(&gpu, &chroma_grid, RADIUS, subsampling, READING_SLOTS)
                .expect("gpu luma motion ring allocates");

            let window_vec_len = (neighbours * luma_grid.mv_stride()) as usize;
            let window_conf_len = (neighbours * luma_grid.conf_stride()) as usize;
            let reading_vec_len = luma_grid.mv_stride() as usize;

            let window_vectors = hashed_vectors(window_vec_len, 0x101);
            let window_conf = hashed_values(window_conf_len, 0x202);
            let reading_vectors = hashed_vectors(reading_vec_len, 0x303);
            let reading_stats = hashed_stats(0x404);

            let luma_layout = FieldLayout::window(&luma_grid);
            let chroma_layout = cubecl_ring.window_layout();
            let gpu_layout = gpu_ring.window_layout();
            assert_eq!(gpu_layout.blocks_x, chroma_layout.blocks_x);
            assert_eq!(gpu_layout.blocks_y, chroma_layout.blocks_y);
            assert_eq!(gpu_layout.step, chroma_layout.step);
            assert_eq!(gpu_layout.blksize, chroma_layout.blksize);
            assert_eq!(gpu_layout.stride, chroma_layout.stride);
            assert_eq!(gpu_ring.confidence_stride(), cubecl_ring.confidence_stride());
            assert_eq!(gpu_ring.subsampling(), cubecl_ring.subsampling());

            let window_vec_bytes = i32::as_bytes(&window_vectors);
            let cubecl_win_vec = cubecl.create_from_slice(window_vec_bytes);
            let cubecl_win_conf = upload(&cubecl, &window_conf);
            let cubecl_dst_vec = cubecl_ring.window_slot(FRAME);
            cubecl_map_luma_fields(
                &cubecl,
                &cubecl_win_vec,
                luma_layout,
                &cubecl_dst_vec,
                chroma_layout,
                subsampling,
                neighbours,
            );

            let cubecl_dst_conf = cubecl_ring.confidence_slot(FRAME);
            let luma_planes = ConfidencePlanes {
                planes: &cubecl_win_conf,
                layout: luma_layout,
                stride: luma_grid.conf_stride(),
            };
            let chroma_planes = ConfidencePlanes {
                planes: &cubecl_dst_conf,
                layout: chroma_layout,
                stride: cubecl_ring.confidence_stride(),
            };
            cubecl_map_luma_confidence(&cubecl, luma_planes, chroma_planes, subsampling, neighbours);

            let reading_vec_bytes = i32::as_bytes(&reading_vectors);
            let cubecl_read_vec = cubecl.create_from_slice(reading_vec_bytes);
            let reading_stats_bytes = u32::as_bytes(&reading_stats);
            let cubecl_read_stats = cubecl.create_from_slice(reading_stats_bytes);
            let cubecl_shared = cubecl_ring.reading_slot(FRAME);
            cubecl_map_luma_fields(
                &cubecl,
                &cubecl_read_vec,
                luma_layout,
                &cubecl_shared.motion,
                chroma_layout,
                subsampling,
                1,
            );
            copy_words_into(
                &cubecl,
                &cubecl_read_stats,
                &cubecl_shared.pair_stats,
                PAIR_STATS_WORDS as usize,
            );

            let gpu_win_vec = gpu
                .upload_read_only(&window_vectors)
                .expect("upload window vectors");
            let gpu_win_conf = gpu
                .upload_read_only(&window_conf)
                .expect("upload window confidence");
            gpu_ring
                .share_window(&gpu, &gpu_win_vec, &gpu_win_conf, &luma_grid, FRAME, neighbours)
                .expect("gpu share_window runs");

            let gpu_read_vec = gpu
                .upload_read_only(&reading_vectors)
                .expect("upload reading vectors");
            let gpu_read_stats = gpu
                .upload_read_only(&reading_stats)
                .expect("upload reading stats");
            gpu_ring
                .share_reading(&gpu, &gpu_read_vec, &gpu_read_stats, &luma_grid, FRAME)
                .expect("gpu share_reading runs");

            let chroma_blocks = (chroma_grid.blocks_x * chroma_grid.blocks_y) as usize;
            let active_vec_words = chroma_blocks * 2;
            let label = format!(
                "{width}x{height} shift {},{}",
                subsampling.shift_x, subsampling.shift_y
            );

            let expected_win_handle = cubecl_ring.read_window(FRAME).expect("cubecl window present");
            let expected_win = read_cubecl_u32(&cubecl, &expected_win_handle);
            let got_win_buf = gpu_ring.read_window(FRAME).expect("gpu window present");
            let got_win: Vec<u32> = gpu.read(&got_win_buf).expect("read gpu window");
            let window_label = format!("{label} window");
            assert_strided_u32_eq(
                &window_label,
                &expected_win,
                &got_win,
                neighbours,
                chroma_grid.mv_stride(),
                active_vec_words,
            );

            let expected_conf_handle = cubecl_ring.confidence_slot(FRAME);
            let expected_conf = read_cubecl(&cubecl, expected_conf_handle);
            let got_conf_buf = gpu_ring.confidence_slot(FRAME);
            let got_conf: Vec<f32> = gpu.read(&got_conf_buf).expect("read gpu confidence");
            let conf_label = format!("{label} confidence");
            assert_strided_f32_eq(
                &conf_label,
                &expected_conf,
                &got_conf,
                neighbours,
                chroma_grid.conf_stride(),
                chroma_blocks,
            );

            let expected_reading = cubecl_ring.read_reading(FRAME).expect("cubecl reading present");
            let got_reading = gpu_ring.read_reading(FRAME).expect("gpu reading present");

            let expected_rmv = read_cubecl_u32(&cubecl, &expected_reading.motion);
            let got_rmv: Vec<u32> = gpu.read(&got_reading.motion).expect("read gpu reading motion");
            let rmv_label = format!("{label} reading motion");
            assert_bits_eq(
                &rmv_label,
                &expected_rmv[..active_vec_words],
                &got_rmv[..active_vec_words],
            );

            let expected_rstats = read_cubecl_u32(&cubecl, &expected_reading.pair_stats);
            let got_rstats: Vec<u32> = gpu.read(&got_reading.pair_stats).expect("read gpu reading stats");
            let rstats_label = format!("{label} reading stats");
            assert_bits_eq(&rstats_label, &expected_rstats, &got_rstats);
        }
    }
}
