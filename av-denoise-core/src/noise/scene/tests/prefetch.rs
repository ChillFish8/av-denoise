use crate::collab::geometry::cell_map_len;
use crate::gpu::{GpuClient, WORD_BYTES};
use crate::motion::chroma_map::Subsampling;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::{PAIR_STATS_WORDS, RingLayout};
use crate::noise::NOISE_WINDOW_RADIUS;
use crate::noise::scene::SceneShape;
use crate::noise::scene::cells::cell_fields::{
    CB,
    CONF_MEAN,
    CR,
    FIELDS,
    LEVEL,
    LOOKS,
    LUMA,
    LUMA_MAX,
    LUMA_MIN,
    MOTION,
    SPATIAL_FINE,
    SPATIAL_MID,
};
use crate::noise::scene::cells::cell_readings_len;
use crate::noise::scene::kernels::PassRing;
use crate::noise::scene::state::SceneReading;
use crate::noise::tests::device_align;
use crate::testing::test_gpu_client;

const TEST_WIDTH: u32 = 128;
const TEST_HEIGHT: u32 = 128;
const LUMA_SUBSAMPLING: Subsampling = Subsampling {
    shift_x: 0,
    shift_y: 0,
};

fn make_readings(width: u32, height: u32, level: f32, frame: u64) -> Vec<f32> {
    let readings_len = cell_readings_len(width, height);
    let mut readings = vec![0.0_f32; readings_len];
    let (cells, _) = readings.as_chunks_mut::<{ FIELDS as usize }>();
    let frame_offset = (frame % 7) as f32 * 0.25;

    for (idx, cell) in cells.iter_mut().enumerate() {
        let luma = 30.0 + (idx % 190) as f32;
        let cell_level = level + frame_offset + (idx % 5) as f32 * 0.1;
        cell[LEVEL as usize] = cell_level;
        cell[SPATIAL_MID as usize] = cell_level;
        cell[SPATIAL_FINE as usize] = cell_level;
        cell[MOTION as usize] = 0.0;
        cell[CONF_MEAN as usize] = 1.0;
        cell[LUMA as usize] = luma;
        cell[LUMA_MIN as usize] = luma - 1.0;
        cell[LUMA_MAX as usize] = luma + 1.0;
        cell[CB as usize] = 128.0;
        cell[CR as usize] = 128.0;
        cell[LOOKS as usize] = 5.0;
    }

    readings
}

fn noisy_plane(width: u32, height: u32, seed: u32, sigma: f32) -> Vec<f32> {
    let pixels = (width * height) as usize;
    let mut out = Vec::with_capacity(pixels);

    for index in 0..pixels as u32 {
        let x = index % width;
        let y = index / width;
        let base = 0.25 + 0.5 * (x as f32 / width as f32 + y as f32 / height as f32) * 0.5;
        let h1 = (index ^ seed).wrapping_mul(2_654_435_761) >> 8;
        let h2 = (index.wrapping_add(17) ^ seed.wrapping_mul(31)).wrapping_mul(2_246_822_519) >> 8;
        let u1 = h1 as f32 / (1 << 24) as f32;
        let u2 = h2 as f32 / (1 << 24) as f32;
        let grain = (u1 + u2 - 1.0) * sigma * 2.45;
        out.push((base + grain).clamp(0.05, 0.95));
    }

    out
}

fn run_tail_stream_ended_case(gpu: &GpuClient, channels: u32) {
    let total_frames = 20_u64;
    let final_frame = total_frames - 1;
    let radius = u64::from(NOISE_WINDOW_RADIUS);
    let steady_end = final_frame - radius;
    let shape = SceneShape {
        width: TEST_WIDTH,
        height: TEST_HEIGHT,
        channels,
        subsampling: LUMA_SUBSAMPLING,
        reach: 2,
        delay: 24,
        bit_depth: 8,
        full_range: true,
    };

    let mut scene = SceneReading::new(gpu, shape).expect("scene reading");
    scene.write_map();

    let mut frame_readings: Vec<Vec<Vec<f32>>> = Vec::with_capacity(total_frames as usize);
    for frame in 0..total_frames {
        let ch0 = make_readings(TEST_WIDTH, TEST_HEIGHT, 4.0, frame);
        let cut = (frame > 0).then_some(false);
        if channels == 2 {
            let ch1 = make_readings(TEST_WIDTH, TEST_HEIGHT, 16.0, frame);
            scene
                .record_channels_for_test(gpu, frame, &[&ch0, &ch1], cut)
                .expect("record 2ch frame");
            frame_readings.push(vec![ch0, ch1]);
        } else {
            scene
                .record_for_test(gpu, frame, &ch0, cut)
                .expect("record 1ch frame");
            frame_readings.push(vec![ch0]);
        }
    }

    gpu.sync().expect("sync recorded frames");

    for centre in 0..=steady_end {
        let _ = scene
            .fit_centre(gpu, centre, final_frame)
            .expect("steady-state fit");
    }

    scene.mark_stream_ended(final_frame);

    let map_len = cell_map_len(TEST_WIDTH, TEST_HEIGHT) * channels as usize;
    for centre in (steady_end + 1)..=final_frame {
        let hits_before = scene.prefetch_hits_for_test();
        let sigmas = scene.fit_centre(gpu, centre, final_frame).expect("tail fit");
        let hits_after = scene.prefetch_hits_for_test();

        assert_eq!(
            hits_after,
            hits_before + 1,
            "tail centre {centre} (channels={channels}) should be a prefetch hit"
        );
        assert_eq!(
            scene.stale_prefetch_discards_for_test(),
            0,
            "tail centre {centre} (channels={channels}) must have 0 stale discards"
        );

        let actual_map = gpu.read::<f32>(scene.map()).expect("read tail map");
        assert_eq!(actual_map.len(), map_len);

        let mut spot = SceneReading::new(gpu, shape).expect("spot scene reading");
        spot.write_map();
        let first = centre.saturating_sub(radius);
        for frame in first..=final_frame {
            let cut = (frame > 0).then_some(false);
            let refs: Vec<&[f32]> = frame_readings[frame as usize].iter().map(Vec::as_slice).collect();
            spot.record_channels_for_test(gpu, frame, &refs, cut)
                .expect("record spot frame");
        }
        let expected_sigmas = spot.fit_centre(gpu, centre, final_frame).expect("spot fit");
        let expected_map = gpu.read::<f32>(spot.map()).expect("read spot map");

        assert_eq!(
            [sigmas[0].to_bits(), sigmas[1].to_bits()],
            [expected_sigmas[0].to_bits(), expected_sigmas[1].to_bits()],
            "tail centre {centre} (channels={channels}) sigma mismatch vs spot fit"
        );
        for (idx, (actual, expected)) in actual_map.iter().zip(&expected_map).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "tail centre {centre} (channels={channels}) map[{idx}] mismatch vs spot fit"
            );
        }
    }

    assert!(
        scene.prefetched_for_test().is_none(),
        "must not prefetch beyond final_frame {final_frame} (channels={channels})"
    );

    scene.reset();

    let short_frames = 5_u64;
    let short_final = short_frames - 1;
    for frame in 0..short_frames {
        let cut = (frame > 0).then_some(false);
        let refs: Vec<&[f32]> = frame_readings[frame as usize].iter().map(Vec::as_slice).collect();
        scene
            .record_channels_for_test(gpu, frame, &refs, cut)
            .expect("record short stream frame");
    }

    scene.mark_stream_ended(short_final);
    let _ = scene.fit_centre(gpu, 0, short_final).expect("short stream fit 0");
    let hits_before_tail = scene.prefetch_hits_for_test();
    for centre in 1..=short_final {
        let _ = scene
            .fit_centre(gpu, centre, short_final)
            .expect("short stream tail fit");
    }
    assert_eq!(
        scene.prefetch_hits_for_test() - hits_before_tail,
        4,
        "short 5-frame stream must hit prefetch on frames 1..=4 (channels={channels})"
    );
    assert_eq!(
        scene.stale_prefetch_discards_for_test(),
        0,
        "short 5-frame stream must have 0 stale discards (channels={channels})"
    );
    assert!(
        scene.prefetched_for_test().is_none(),
        "short stream must not prefetch beyond final frame (channels={channels})"
    );

    scene.reset();

    for frame in 0..short_frames {
        let cut = (frame > 0).then_some(false);
        let refs: Vec<&[f32]> = frame_readings[frame as usize].iter().map(Vec::as_slice).collect();
        scene
            .record_channels_for_test(gpu, frame, &refs, cut)
            .expect("record post-reset frame");
    }
    let _ = scene
        .fit_centre(gpu, 0, short_final)
        .expect("post-reset steady fit 0");
    assert!(
        scene.prefetched_for_test().is_none(),
        "stream_ended_at must not leak across reset into a subsequent steady-state stream"
    );
}

#[test]
fn gpu_scene_reading_tail_stream_ended_prefetches_final_radius_without_misses() {
    let gpu = test_gpu_client();
    run_tail_stream_ended_case(&gpu, 1);
    run_tail_stream_ended_case(&gpu, 2);
}

#[test]
fn gpu_scene_reading_seed_first_frame_polls_ready_prefetch() {
    let gpu = test_gpu_client();
    let radius = u64::from(NOISE_WINDOW_RADIUS);
    let shape = SceneShape {
        width: TEST_WIDTH,
        height: TEST_HEIGHT,
        channels: 1,
        subsampling: LUMA_SUBSAMPLING,
        reach: 2,
        delay: NOISE_WINDOW_RADIUS + 4,
        bit_depth: 8,
        full_range: true,
    };

    let mut scene = SceneReading::new(&gpu, shape).expect("scene reading");
    let grid = PassGrid::for_level(TEST_WIDTH, TEST_HEIGHT, &FINE);
    let layout = RingLayout::new(&grid, 2, 2, device_align(&gpu));
    let word = WORD_BYTES as usize;
    let vector_words = layout.vector_bytes() as usize / word;
    let stats_words = layout.stats_bytes() as usize / word;
    let confidence_words = layout.confidence_bytes() as usize / word;

    let vectors = gpu.upload_read_only(&vec![0_i32; vector_words]).expect("vectors");
    let offsets = gpu
        .upload_read_only(&vec![0.0_f32; vector_words])
        .expect("offsets");
    let confidence = gpu
        .upload_read_only(&vec![1.0_f32; confidence_words])
        .expect("confidence");
    let stats = gpu.upload_read_only(&vec![0_u32; stats_words]).expect("stats");
    let ring = PassRing {
        vectors: &vectors,
        offsets: &offsets,
        confidence: &confidence,
        stats: &stats,
        layout: &layout,
    };

    for frame in 0..=radius {
        let data = noisy_plane(TEST_WIDTH, TEST_HEIGHT, 100 + frame as u32 * 37, 0.02);
        let plane = gpu.upload_read_only(&data).expect("plane");
        scene.store_plane(&gpu, &plane, 0, frame).expect("store plane");

        let held: Vec<i32> = if frame == 0 {
            Vec::new()
        } else if frame == 1 {
            vec![-1]
        } else {
            vec![-2, -1]
        };
        let pair_stats = (frame > 0).then(|| {
            let offset = layout.stats_offset(0, -1) as u64;
            stats.range(offset, PAIR_STATS_WORDS * WORD_BYTES)
        });
        scene
            .queue_frame(&gpu, &ring, 0, frame, &held, pair_stats)
            .expect("queue frame");
    }

    gpu.sync().expect("sync queued frames");
    scene.poll_ready_and_prefetch().expect("poll ready and prefetch");

    let prefetched = scene.prefetched_for_test();
    assert!(
        matches!(prefetched, Some((0, last, _)) if last == radius),
        "expected centre 0 prefetched with last={radius}, got {prefetched:?}"
    );

    let _ = scene.fit_centre(&gpu, 0, radius).expect("fit centre 0");
    assert_eq!(
        scene.prefetch_hits_for_test(),
        1,
        "first frame fit after poll_ready_and_prefetch should be a prefetch hit"
    );
}

fn run_offloaded_ingest_case(gpu: &GpuClient, channels: u32) {
    let shape = SceneShape {
        width: TEST_WIDTH,
        height: TEST_HEIGHT,
        channels,
        subsampling: LUMA_SUBSAMPLING,
        reach: 2,
        delay: 24,
        bit_depth: 8,
        full_range: true,
    };

    let mut scene = SceneReading::new(gpu, shape).expect("scene reading");
    scene.write_map();

    let mut all_frames: Vec<Vec<Vec<f32>>> = Vec::with_capacity(15);
    for frame in 0..15_u64 {
        let base_level = if frame >= 10 { 28.0 } else { 4.0 };
        let ch0 = make_readings(TEST_WIDTH, TEST_HEIGHT, base_level, frame);
        let cut = (frame > 0).then_some(frame == 10);
        if channels == 2 {
            let ch1 = make_readings(TEST_WIDTH, TEST_HEIGHT, base_level * 2.5, frame);
            scene
                .record_channels_for_test(gpu, frame, &[&ch0, &ch1], cut)
                .expect("record 2ch frame");
            all_frames.push(vec![ch0, ch1]);
        } else {
            scene
                .record_for_test(gpu, frame, &ch0, cut)
                .expect("record 1ch frame");
            all_frames.push(vec![ch0]);
        }
    }

    // (a) Fit centre=4 with newest=8 (last=8 < 14 already ingested): frames 9..=14 must NOT leak!
    let actual_sigmas = scene.fit_centre(gpu, 4, 8).expect("fit centre 4 bounded at 8");
    let actual_map = gpu.read::<f32>(scene.map()).expect("read map");

    let mut spot = SceneReading::new(gpu, shape).expect("spot scene reading");
    spot.write_map();
    for frame in 0..=8_u64 {
        let cut = (frame > 0).then_some(false);
        let refs: Vec<&[f32]> = all_frames[frame as usize].iter().map(Vec::as_slice).collect();
        spot.record_channels_for_test(gpu, frame, &refs, cut)
            .expect("record spot frame");
    }
    let expected_sigmas = spot.fit_centre(gpu, 4, 8).expect("spot fit centre 4");
    let expected_map = gpu.read::<f32>(spot.map()).expect("read spot map");

    assert_eq!(
        [actual_sigmas[0].to_bits(), actual_sigmas[1].to_bits()],
        [expected_sigmas[0].to_bits(), expected_sigmas[1].to_bits()],
        "bounded fit (last=8 < 14) must match spot fit bit-identically (channels={channels})"
    );
    for (idx, (actual, expected)) in actual_map.iter().zip(&expected_map).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "bounded fit map[{idx}] mismatch (channels={channels})"
        );
    }

    // (b) Start prefetch on centre=5 (via fit_centre(4, 14)), then overwrite frame <= prefetched.last
    // and verify the stale prefetch is discarded and recomputed cleanly.
    let _ = scene.fit_centre(gpu, 4, 14).expect("fit centre 4 full");
    assert!(
        matches!(scene.prefetched_for_test(), Some((5, _, _))),
        "centre 5 should be prefetched after fit_centre(4, 14)"
    );
    let overwritten_ch0 = make_readings(TEST_WIDTH, TEST_HEIGHT, 64.0, 5);
    if channels == 2 {
        let overwritten_ch1 = make_readings(TEST_WIDTH, TEST_HEIGHT, 80.0, 5);
        scene
            .record_channels_for_test(gpu, 5, &[&overwritten_ch0, &overwritten_ch1], Some(false))
            .expect("overwrite frame 5");
    } else {
        scene
            .record_for_test(gpu, 5, &overwritten_ch0, Some(false))
            .expect("overwrite frame 5");
    }
    let discards_before = scene.stale_prefetch_discards_for_test();
    let _ = scene
        .fit_centre(gpu, 5, 14)
        .expect("fit centre 5 after overwrite");
    assert_eq!(
        scene.stale_prefetch_discards_for_test(),
        discards_before + 1,
        "overwriting frame <= prefetched.last must discard stale prefetch (channels={channels})"
    );

    // (c) With a prefetch in flight on centre=6, call reset() and run a 5x higher-noise stream.
    assert!(
        matches!(scene.prefetched_for_test(), Some((6, _, _))),
        "centre 6 should be prefetched before reset"
    );
    scene.reset();

    let high_ch0 = make_readings(TEST_WIDTH, TEST_HEIGHT, 100.0, 0);
    let high_ch1 = make_readings(TEST_WIDTH, TEST_HEIGHT, 140.0, 0);
    if channels == 2 {
        scene
            .record_channels_for_test(gpu, 0, &[&high_ch0, &high_ch1], None)
            .expect("record post-reset high-noise frame 0");
    } else {
        scene
            .record_for_test(gpu, 0, &high_ch0, None)
            .expect("record post-reset high-noise frame 0");
    }
    let post_reset_sigmas = scene.fit_centre(gpu, 0, 0).expect("fit post-reset frame 0");

    let mut spot_high = SceneReading::new(gpu, shape).expect("spot high-noise reading");
    if channels == 2 {
        spot_high
            .record_channels_for_test(gpu, 0, &[&high_ch0, &high_ch1], None)
            .expect("record spot high-noise frame 0");
    } else {
        spot_high
            .record_for_test(gpu, 0, &high_ch0, None)
            .expect("record spot high-noise frame 0");
    }
    let expected_high = spot_high
        .fit_centre(gpu, 0, 0)
        .expect("spot fit post-reset frame 0");

    assert_eq!(
        [post_reset_sigmas[0].to_bits(), post_reset_sigmas[1].to_bits()],
        [expected_high[0].to_bits(), expected_high[1].to_bits()],
        "post-reset frame 0 must return new stream sigma without reply desync (channels={channels})"
    );
}

#[test]
fn gpu_scene_reading_offloaded_ingest_matches_spot_fits_across_cuts_and_chroma() {
    let gpu = test_gpu_client();
    run_offloaded_ingest_case(&gpu, 1);
    run_offloaded_ingest_case(&gpu, 2);
}
