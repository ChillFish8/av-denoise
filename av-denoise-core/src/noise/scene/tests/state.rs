use crate::collab::geometry::cell_map_len;
use crate::engine::{ChromaLayout, ChromaSiting, Geometry, SampleFormat};
use crate::gpu::WORD_BYTES;
use crate::motion::chroma_map::Subsampling;
use crate::motion::flow::compose::{ComposeScratch, ComposedSceneLags, MAX_COMPOSE_STEPS};
use crate::motion::flow::ring::{FlowRing, FlowRingLayout};
use crate::motion::luma_ring::LumaMotionRing;
use crate::motion::pass::constants::STATS_CUT;
use crate::motion::pass::grid::{PassGrid, fine_motion_ctx};
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::{PAIR_STATS_WORDS, RingLayout};
use crate::noise::NOISE_WINDOW_RADIUS;
use crate::noise::colour::ColourGrid;
use crate::noise::colour_blocks::ColourBlocks;
use crate::noise::scene::SceneShape;
use crate::noise::scene::kernels::PassRing;
use crate::noise::scene::state::SceneReading;
use crate::noise::tests::device_align;
use crate::testing::test_gpu_client;

const WIDTH: u32 = 256;
const HEIGHT: u32 = 192;
const REACH: u32 = 2;
const DELAY: u32 = 12;
const RING_SLOTS: u32 = 2;
const STREAM_FRAMES: u64 = 12;
const CUT_FRAME: u64 = 6;

const LUMA_SUBSAMPLING: Subsampling = Subsampling {
    shift_x: 0,
    shift_y: 0,
};

fn test_shape() -> SceneShape {
    SceneShape {
        width: WIDTH,
        height: HEIGHT,
        channels: 1,
        subsampling: LUMA_SUBSAMPLING,
        reach: REACH,
        delay: DELAY,
        bit_depth: 8,
        full_range: true,
    }
}

fn test_geometry() -> Geometry {
    Geometry {
        width: WIDTH,
        height: HEIGHT,
        chroma: ChromaLayout::Yuv420,
        chroma_siting: ChromaSiting::Left,
        input: SampleFormat::F32,
        output: SampleFormat::F32,
        full_range: true,
    }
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

#[test]
fn gpu_scene_reading_store_plane_and_fit() {
    let gpu = test_gpu_client();

    let shape = test_shape();
    let mut gpu_scene = SceneReading::new(&gpu, shape).expect("gpu scene reading");
    gpu_scene.write_map();
    gpu_scene.start_trace();

    let geometry = test_geometry();
    let gpu_blocks = ColourBlocks::new(&gpu, geometry, STREAM_FRAMES as usize)
        .expect("gpu colour blocks")
        .expect("yuv420 allocates colour blocks");
    gpu_scene.read_colour(gpu_blocks.source(ColourGrid::Luma));

    let grid = PassGrid::for_level(WIDTH, HEIGHT, &FINE);
    let gpu_layout = RingLayout::new(&grid, REACH, RING_SLOTS, device_align(&gpu));

    let word = WORD_BYTES as usize;
    let vector_words = gpu_layout.vector_bytes() as usize / word;
    let stats_words = gpu_layout.stats_bytes() as usize / word;
    let gpu_vectors = gpu
        .upload_read_only(&vec![0_i32; vector_words])
        .expect("gpu vectors");
    let gpu_offsets = gpu
        .upload_read_only(&vec![0.0_f32; vector_words])
        .expect("gpu offsets");
    let confidence_words = gpu_layout.confidence_bytes() as usize / word;
    let gpu_confidence = gpu
        .upload_read_only(&vec![1.0_f32; confidence_words])
        .expect("gpu confidence");
    let gpu_stats = gpu
        .upload_read_only(&vec![0_u32; stats_words])
        .expect("gpu stats");
    let gpu_ring = PassRing {
        vectors: &gpu_vectors,
        offsets: &gpu_offsets,
        confidence: &gpu_confidence,
        stats: &gpu_stats,
        layout: &gpu_layout,
    };

    let frame_pixels = (WIDTH * HEIGHT) as usize;
    let ring_capacity = 3usize;
    let mut input_ring_host = vec![0.0_f32; frame_pixels * ring_capacity];

    let no_cut_words = [0_u32; PAIR_STATS_WORDS as usize];
    let mut cut_words = [0_u32; PAIR_STATS_WORDS as usize];
    cut_words[STATS_CUT as usize] = 1;
    let gpu_no_cut = gpu.upload_read_only(&no_cut_words).expect("gpu no cut");
    let gpu_cut = gpu.upload_read_only(&cut_words).expect("gpu cut");

    let mut luma_frames = Vec::with_capacity(STREAM_FRAMES as usize);
    for frame in 0..STREAM_FRAMES {
        let sigma = if frame < CUT_FRAME { 0.025 } else { 0.05 };
        let seed = 300 + frame as u32 * 97;
        let luma_data = noisy_plane(WIDTH, HEIGHT, seed, sigma);
        let cb_data = noisy_plane(WIDTH / 2, HEIGHT / 2, seed + 11, 0.015);
        let cr_data = noisy_plane(WIDTH / 2, HEIGHT / 2, seed + 23, 0.015);

        let gpu_y = gpu.upload_read_only(&luma_data).expect("gpu y");
        let gpu_cb = gpu.upload_read_only(&cb_data).expect("gpu cb");
        let gpu_cr = gpu.upload_read_only(&cr_data).expect("gpu cr");
        gpu_blocks
            .queue([&gpu_y, &gpu_cb, &gpu_cr], frame as u32)
            .expect("gpu colour means");

        luma_frames.push(luma_data);
    }

    for frame in 0..STREAM_FRAMES {
        let ring_slot = (frame as usize) % ring_capacity;
        let offset = (ring_slot * frame_pixels) as u32;
        let start = ring_slot * frame_pixels;
        input_ring_host[start..start + frame_pixels].copy_from_slice(&luma_frames[frame as usize]);

        let gpu_input_ring = gpu.upload_read_only(&input_ring_host).expect("gpu input ring");

        gpu_scene
            .store_plane(&gpu, &gpu_input_ring, offset, frame)
            .expect("gpu store_plane");

        let held: Vec<i32> = if frame == 0 {
            Vec::new()
        } else if frame == 1 {
            vec![-1]
        } else {
            vec![-2, -1]
        };

        let gpu_pair = if frame == 0 {
            None
        } else if frame == CUT_FRAME {
            Some(gpu_cut.whole())
        } else {
            Some(gpu_no_cut.whole())
        };

        gpu_scene
            .queue_frame(&gpu, &gpu_ring, 0, frame, &held, gpu_pair)
            .expect("gpu queue_frame");
    }

    let newest = STREAM_FRAMES - 1;
    let mut sigmas = Vec::with_capacity(STREAM_FRAMES as usize);
    for centre in 0..STREAM_FRAMES {
        let gpu_sigmas = gpu_scene
            .fit_centre(&gpu, centre, newest)
            .expect("gpu fit_centre");
        let gpu_sigma = gpu_sigmas[0];
        assert_eq!(gpu_sigmas[1], 0.0);
        assert!(
            gpu_sigma.is_finite() && gpu_sigma > 0.0,
            "frame {centre} sigma invalid: {gpu_sigma}"
        );

        let gpu_refit = gpu_scene.fit_centre(&gpu, centre, newest).expect("gpu refit");
        assert_eq!(gpu_refit[0].to_bits(), gpu_sigma.to_bits());
        assert_eq!(gpu_refit[1].to_bits(), 0.0_f32.to_bits());

        let gpu_sigma_word = gpu.read::<f32>(gpu_scene.sigma_buffer()).expect("gpu sigma buf");
        assert_eq!(gpu_sigma_word.len(), 2);
        assert_eq!(gpu_sigma_word[0].to_bits(), gpu_sigma.to_bits());
        assert_eq!(gpu_sigma_word[1].to_bits(), 0.0_f32.to_bits());

        let gpu_map = gpu.read::<f32>(gpu_scene.map()).expect("gpu map");
        assert!(
            gpu_map.iter().all(|value| value.is_finite() && *value >= 0.0),
            "frame {centre} map has invalid values"
        );
        sigmas.push(gpu_sigma);
    }

    assert!(
        sigmas[CUT_FRAME as usize + 2] > sigmas[2] * 1.3,
        "sigma should jump across the cut: before={} after={}",
        sigmas[2],
        sigmas[CUT_FRAME as usize + 2]
    );

    let gpu_trace = gpu_scene.take_trace();
    let cut_frames: Vec<u64> = gpu_trace
        .cuts
        .iter()
        .filter_map(|&(frame, is_cut)| is_cut.then_some(frame))
        .collect();
    assert_eq!(cut_frames, vec![CUT_FRAME]);
    assert_eq!(gpu_trace.fits.len(), STREAM_FRAMES as usize);

    gpu_scene.set_bit_depth(10);
    gpu_scene.set_full_range(false);
    let (low, high) = gpu_scene.limits();
    assert!(low < high);

    gpu_scene.reset();
    assert!(gpu_scene.prefetched_for_test().is_none());
}

#[test]
fn gpu_scene_reading_drop_joins_prefetched_worker() {
    let gpu = test_gpu_client();
    let shape = SceneShape {
        width: 64,
        height: 64,
        channels: 1,
        subsampling: LUMA_SUBSAMPLING,
        reach: 2,
        delay: 12,
        bit_depth: 8,
        full_range: true,
    };
    let mut scene = SceneReading::new(&gpu, shape).expect("gpu scene reading");
    let readings_len = crate::noise::scene::cells::cell_readings_len(shape.width, shape.height);
    let readings = vec![0.0_f32; readings_len];

    let total_frames = u64::from(NOISE_WINDOW_RADIUS) + 3;
    for frame in 0..total_frames {
        scene
            .record_for_test(&gpu, frame, &readings, Some(false))
            .expect("record frame");
    }

    let newest = total_frames - 1;
    let _sigma = scene.fit_centre(&gpu, 0, newest).expect("fit centre 0");
    assert!(
        scene.prefetched_for_test().is_some(),
        "centre 1 should be prefetched on a worker thread"
    );

    drop(scene);
}

#[test]
fn gpu_scene_reading_trace_preserves_distinct_frame_maps() {
    let gpu = test_gpu_client();
    let shape = SceneShape {
        width: 64,
        height: 64,
        channels: 1,
        subsampling: LUMA_SUBSAMPLING,
        reach: 2,
        delay: 12,
        bit_depth: 8,
        full_range: true,
    };
    let mut scene = SceneReading::new(&gpu, shape).expect("gpu scene reading");
    scene.write_map();
    scene.start_trace();

    let fields = crate::noise::scene::cells::cell_fields::FIELDS as usize;
    let level_idx = crate::noise::scene::cells::cell_fields::LEVEL as usize;
    let luma_idx = crate::noise::scene::cells::cell_fields::LUMA as usize;
    let luma_min_idx = crate::noise::scene::cells::cell_fields::LUMA_MIN as usize;
    let luma_max_idx = crate::noise::scene::cells::cell_fields::LUMA_MAX as usize;
    let cb_idx = crate::noise::scene::cells::cell_fields::CB as usize;
    let cr_idx = crate::noise::scene::cells::cell_fields::CR as usize;
    let looks_idx = crate::noise::scene::cells::cell_fields::LOOKS as usize;
    let readings_len = crate::noise::scene::cells::cell_readings_len(shape.width, shape.height);

    let make_readings = |level: f32| {
        let mut readings = vec![0.0_f32; readings_len];
        for cell in readings.chunks_exact_mut(fields) {
            cell[level_idx] = level;
            cell[luma_idx] = 128.0;
            cell[luma_min_idx] = 100.0;
            cell[luma_max_idx] = 150.0;
            cell[cb_idx] = 128.0;
            cell[cr_idx] = 128.0;
            cell[looks_idx] = 5.0;
        }

        readings
    };

    let low = make_readings(4.0);
    let high = make_readings(25.0);
    scene.record_for_test(&gpu, 0, &low, None).expect("record 0");
    scene
        .record_for_test(&gpu, 1, &high, Some(true))
        .expect("record 1");

    let low_sigma = scene.fit_centre(&gpu, 0, 1).expect("fit 0")[0] * 255.0;
    let high_sigma = scene.fit_centre(&gpu, 1, 1).expect("fit 1")[0] * 255.0;

    let trace = scene.take_trace();
    assert_eq!(trace.fits.len(), 2);

    let map0 = trace.fits[0].map.as_ref().expect("trace 0 map");
    let map1 = trace.fits[1].map.as_ref().expect("trace 1 map");
    assert_ne!(format!("{map0:?}"), format!("{map1:?}"));

    let host_map0 = gpu.read::<f32>(map0).expect("read map 0");
    let host_map1 = gpu.read::<f32>(map1).expect("read map 1");
    assert!(
        host_map0.iter().all(|&value| (value - low_sigma).abs() < 1.0e-4),
        "first traced map was overwritten: {:?}",
        &host_map0[..4]
    );
    assert!(
        host_map1.iter().all(|&value| (value - high_sigma).abs() < 1.0e-4),
        "second traced map unexpected: {:?}",
        &host_map1[..4]
    );
    assert!(
        (high_sigma / low_sigma - 2.5).abs() < 1.0e-4,
        "expected 2.5x sigma ratio, got {high_sigma} / {low_sigma}"
    );
}

#[test]
fn gpu_scene_reading_reuses_map_buffer_when_untraced() {
    let gpu = test_gpu_client();
    let shape = SceneShape {
        width: 64,
        height: 64,
        channels: 1,
        subsampling: LUMA_SUBSAMPLING,
        reach: 2,
        delay: 12,
        bit_depth: 8,
        full_range: true,
    };
    let mut scene = SceneReading::new(&gpu, shape).expect("gpu scene reading");
    scene.write_map();

    let fields = crate::noise::scene::cells::cell_fields::FIELDS as usize;
    let level_idx = crate::noise::scene::cells::cell_fields::LEVEL as usize;
    let luma_idx = crate::noise::scene::cells::cell_fields::LUMA as usize;
    let luma_min_idx = crate::noise::scene::cells::cell_fields::LUMA_MIN as usize;
    let luma_max_idx = crate::noise::scene::cells::cell_fields::LUMA_MAX as usize;
    let cb_idx = crate::noise::scene::cells::cell_fields::CB as usize;
    let cr_idx = crate::noise::scene::cells::cell_fields::CR as usize;
    let looks_idx = crate::noise::scene::cells::cell_fields::LOOKS as usize;
    let readings_len = crate::noise::scene::cells::cell_readings_len(shape.width, shape.height);

    let make_readings = |level: f32| {
        let mut readings = vec![0.0_f32; readings_len];
        for cell in readings.chunks_exact_mut(fields) {
            cell[level_idx] = level;
            cell[luma_idx] = 128.0;
            cell[luma_min_idx] = 100.0;
            cell[luma_max_idx] = 150.0;
            cell[cb_idx] = 128.0;
            cell[cr_idx] = 128.0;
            cell[looks_idx] = 5.0;
        }

        readings
    };

    let low = make_readings(4.0);
    let high = make_readings(25.0);
    scene.record_for_test(&gpu, 0, &low, None).expect("record 0");
    scene
        .record_for_test(&gpu, 1, &high, Some(true))
        .expect("record 1");

    let initial_id = format!("{:?}", scene.map());
    let low_sigma = scene.fit_centre(&gpu, 0, 1).expect("fit 0")[0] * 255.0;
    let first_id = format!("{:?}", scene.map());
    let first_map = gpu.read::<f32>(scene.map()).expect("read map 0");

    let high_sigma = scene.fit_centre(&gpu, 1, 1).expect("fit 1")[0] * 255.0;
    let second_id = format!("{:?}", scene.map());
    let second_map = gpu.read::<f32>(scene.map()).expect("read map 1");

    assert_eq!(initial_id, first_id, "untraced fit should reuse self.map");
    assert_eq!(first_id, second_id, "untraced refit should reuse self.map");
    assert!(first_map.iter().all(|&value| (value - low_sigma).abs() < 1.0e-4));
    assert!(
        second_map
            .iter()
            .all(|&value| (value - high_sigma).abs() < 1.0e-4)
    );
    assert!((high_sigma / low_sigma - 2.5).abs() < 1.0e-4);
}

#[test]
fn gpu_scene_reading_queue_frame_prefetches_steady_state_and_skips_incomplete() {
    let gpu = test_gpu_client();
    let shape = test_shape();
    let mut scene = SceneReading::new(&gpu, shape).expect("gpu scene reading");

    let grid = PassGrid::for_level(WIDTH, HEIGHT, &FINE);
    let layout = RingLayout::new(&grid, REACH, RING_SLOTS, device_align(&gpu));
    let word = WORD_BYTES as usize;
    let vector_words = layout.vector_bytes() as usize / word;
    let stats_words = layout.stats_bytes() as usize / word;
    let vectors = gpu
        .upload_read_only(&vec![0_i32; vector_words])
        .expect("gpu vectors");
    let offsets = gpu
        .upload_read_only(&vec![0.0_f32; vector_words])
        .expect("gpu offsets");
    let confidence_words = layout.confidence_bytes() as usize / word;
    let confidence = gpu
        .upload_read_only(&vec![1.0_f32; confidence_words])
        .expect("gpu confidence");
    let stats = gpu
        .upload_read_only(&vec![0_u32; stats_words])
        .expect("gpu stats");
    let ring = PassRing {
        vectors: &vectors,
        offsets: &offsets,
        confidence: &confidence,
        stats: &stats,
        layout: &layout,
    };
    let no_cut_words = [0_u32; PAIR_STATS_WORDS as usize];
    let gpu_no_cut = gpu.upload_read_only(&no_cut_words).expect("gpu no cut");

    let radius = u64::from(NOISE_WINDOW_RADIUS);
    let plane_data = noisy_plane(WIDTH, HEIGHT, 77, 0.03);
    let plane_buf = gpu.upload_read_only(&plane_data).expect("gpu plane");

    // Out-of-order insert at frame == radius with earlier frames missing must not fail or prefetch.
    scene
        .store_plane(&gpu, &plane_buf, 0, radius)
        .expect("store out of order");
    scene
        .queue_frame(&gpu, &ring, 0, radius, &[], Some(gpu_no_cut.whole()))
        .expect("out-of-order queue_frame must succeed");
    gpu.sync().expect("sync out of order");
    scene.drain_ready_for_test().expect("drain out of order");
    assert!(
        scene.prefetched_for_test().is_none(),
        "incomplete window must not start a prefetch"
    );

    scene.reset();

    // Steady-state sequential queueing starts prefetching centre 0 once frame == radius arrives.
    for frame in 0..=radius {
        scene
            .store_plane(&gpu, &plane_buf, 0, frame)
            .expect("store sequential");
        let pair = (frame > 0).then(|| gpu_no_cut.whole());
        scene
            .queue_frame(&gpu, &ring, 0, frame, &[], pair)
            .expect("queue sequential");
    }

    gpu.sync().expect("sync sequential");
    scene.drain_ready_for_test().expect("drain sequential");

    let prefetched = scene
        .prefetched_for_test()
        .expect("steady-state queue_frame should prefetch centre 0");
    assert_eq!((prefetched.0, prefetched.1), (0, radius));

    let sigmas = scene.fit_centre(&gpu, 0, radius).expect("fit centre 0");
    assert!(sigmas[0].is_finite());
    assert_eq!(sigmas[1], 0.0);

    // Re-queueing frame == radius when (0, radius) is already fitted must not launch a redundant prefetch.
    scene
        .queue_frame(&gpu, &ring, 0, radius, &[], Some(gpu_no_cut.whole()))
        .expect("re-queue frame");
    gpu.sync().expect("sync re-queue");
    scene.drain_ready_for_test().expect("drain re-queue");
    assert!(
        scene.prefetched_for_test().is_none(),
        "already-fitted window must not be prefetched again"
    );
}

#[test]
fn gpu_scene_reading_steady_state_nl4d_pattern_never_clobbers_prefetch() {
    let gpu = test_gpu_client();
    let shape = test_shape();
    let mut streamed = SceneReading::new(&gpu, shape).expect("streamed scene reading");
    streamed.write_map();

    let grid = PassGrid::for_level(WIDTH, HEIGHT, &FINE);
    let layout = RingLayout::new(&grid, REACH, RING_SLOTS, device_align(&gpu));
    let word = WORD_BYTES as usize;
    let vector_words = layout.vector_bytes() as usize / word;
    let stats_words = layout.stats_bytes() as usize / word;
    let vectors = gpu
        .upload_read_only(&vec![0_i32; vector_words])
        .expect("gpu vectors");
    let offsets = gpu
        .upload_read_only(&vec![0.0_f32; vector_words])
        .expect("gpu offsets");
    let confidence_words = layout.confidence_bytes() as usize / word;
    let confidence = gpu
        .upload_read_only(&vec![1.0_f32; confidence_words])
        .expect("gpu confidence");
    let stats = gpu
        .upload_read_only(&vec![0_u32; stats_words])
        .expect("gpu stats");
    let ring = PassRing {
        vectors: &vectors,
        offsets: &offsets,
        confidence: &confidence,
        stats: &stats,
        layout: &layout,
    };
    let no_cut_words = [0_u32; PAIR_STATS_WORDS as usize];
    let gpu_no_cut = gpu.upload_read_only(&no_cut_words).expect("gpu no cut");

    let steady_frames = 20_u64;
    let lookahead = 10_u64;
    let total_queued = steady_frames + lookahead;
    let mut plane_buffers = Vec::with_capacity(total_queued as usize);
    for frame in 0..total_queued {
        let seed = 900 + frame as u32 * 53;
        let plane = noisy_plane(WIDTH, HEIGHT, seed, 0.03);
        let uploaded = gpu.upload_read_only(&plane).expect("upload frame");
        plane_buffers.push(uploaded);
    }

    // Prime frames 0..=9 before the first steady-state fit at centre 0.
    for frame in 0..lookahead {
        streamed
            .store_plane(&gpu, &plane_buffers[frame as usize], 0, frame)
            .expect("store prime plane");
        let held: Vec<i32> = if frame == 0 {
            Vec::new()
        } else if frame == 1 {
            vec![-1]
        } else {
            vec![-2, -1]
        };
        let pair = (frame > 0).then(|| gpu_no_cut.whole());
        streamed
            .queue_frame(&gpu, &ring, 0, frame, &held, pair)
            .expect("queue prime frame");
    }

    let mut streamed_results = Vec::with_capacity(steady_frames as usize);
    for step in 0..steady_frames {
        let queue_idx = step + lookahead;
        let centre = step;

        gpu.sync().expect("sync before steady queue");
        streamed
            .store_plane(&gpu, &plane_buffers[queue_idx as usize], 0, queue_idx)
            .expect("store steady plane");
        streamed
            .queue_frame(&gpu, &ring, 0, queue_idx, &[-2, -1], Some(gpu_no_cut.whole()))
            .expect("queue steady frame");

        let sigma = streamed
            .fit_centre(&gpu, centre, queue_idx)
            .expect("fit steady centre");
        let map = gpu.read::<f32>(streamed.map()).expect("read steady map");
        streamed_results.push((sigma, map));
    }

    assert_eq!(
        streamed.stale_prefetch_discards_for_test(),
        0,
        "steady-state streaming must never discard a prefetched fit"
    );
    assert_eq!(
        streamed.prefetch_hits_for_test(),
        steady_frames,
        "every steady-state fit_centre should hit the prefetch worker"
    );

    // Compare bit-identically against spot fits with no prefetch reuse.
    let radius = u64::from(NOISE_WINDOW_RADIUS);
    for (step, (streamed_sigma, streamed_map)) in streamed_results.iter().enumerate() {
        let centre = step as u64;
        let newest = centre + lookahead;
        let first = centre.saturating_sub(radius);
        let last = newest.min(centre + radius);

        let mut spot = SceneReading::new(&gpu, shape).expect("spot scene reading");
        spot.write_map();
        let store_first = first.saturating_sub(2);
        for frame in store_first..=last {
            spot.store_plane(&gpu, &plane_buffers[frame as usize], 0, frame)
                .expect("store spot plane");
            if frame >= first {
                let held: Vec<i32> = if frame == 0 {
                    Vec::new()
                } else if frame == 1 {
                    vec![-1]
                } else {
                    vec![-2, -1]
                };
                let pair = (frame > 0).then(|| gpu_no_cut.whole());
                spot.queue_frame(&gpu, &ring, 0, frame, &held, pair)
                    .expect("queue spot frame");
            }
        }

        let spot_sigma = spot.fit_centre(&gpu, centre, newest).expect("spot fit");
        let spot_map = gpu.read::<f32>(spot.map()).expect("read spot map");

        assert_eq!(
            streamed_sigma[0].to_bits(),
            spot_sigma[0].to_bits(),
            "sigma mismatch at centre {centre}"
        );
        assert_eq!(
            streamed_sigma[1].to_bits(),
            spot_sigma[1].to_bits(),
            "channel 1 sigma mismatch at centre {centre}"
        );
        assert_eq!(
            streamed_map.len(),
            spot_map.len(),
            "map length mismatch at centre {centre}"
        );
        for (index, (got, want)) in streamed_map.iter().zip(&spot_map).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "map mismatch at centre {centre} cell {index}"
            );
        }
    }
}

#[test]
fn gpu_scene_reading_drain_reads_through_handles_non_monotonic_inserts() {
    let gpu = test_gpu_client();
    let shape = test_shape();
    let mut scene = SceneReading::new(&gpu, shape).expect("gpu scene reading");
    scene.start_trace();

    let grid = PassGrid::for_level(WIDTH, HEIGHT, &FINE);
    let layout = RingLayout::new(&grid, REACH, RING_SLOTS, device_align(&gpu));
    let word = WORD_BYTES as usize;
    let vector_words = layout.vector_bytes() as usize / word;
    let stats_words = layout.stats_bytes() as usize / word;
    let vectors = gpu
        .upload_read_only(&vec![0_i32; vector_words])
        .expect("gpu vectors");
    let offsets = gpu
        .upload_read_only(&vec![0.0_f32; vector_words])
        .expect("gpu offsets");
    let confidence_words = layout.confidence_bytes() as usize / word;
    let confidence = gpu
        .upload_read_only(&vec![1.0_f32; confidence_words])
        .expect("gpu confidence");
    let stats = gpu
        .upload_read_only(&vec![0_u32; stats_words])
        .expect("gpu stats");
    let ring = PassRing {
        vectors: &vectors,
        offsets: &offsets,
        confidence: &confidence,
        stats: &stats,
        layout: &layout,
    };
    let mut cut_words = [0_u32; PAIR_STATS_WORDS as usize];
    cut_words[STATS_CUT as usize] = 1;
    let no_cut_words = [0_u32; PAIR_STATS_WORDS as usize];
    let gpu_cut = gpu.upload_read_only(&cut_words).expect("gpu cut");
    let gpu_no_cut = gpu.upload_read_only(&no_cut_words).expect("gpu no cut");

    let plane = noisy_plane(WIDTH, HEIGHT, 123, 0.03);
    let plane_buf = gpu.upload_read_only(&plane).expect("gpu plane");

    // Queue a higher-numbered frame ahead of 0..=4 to exercise non-monotonic pending_reads.
    let order = [5_u64, 0, 1, 2, 3, 4];
    for frame in order {
        scene
            .store_plane(&gpu, &plane_buf, 0, frame)
            .expect("store non-monotonic");
        let pair = if frame == 4 {
            Some(gpu_cut.whole())
        } else if frame > 0 {
            Some(gpu_no_cut.whole())
        } else {
            None
        };
        scene
            .queue_frame(&gpu, &ring, 0, frame, &[], pair)
            .expect("queue non-monotonic");
    }

    let sigmas = scene
        .fit_centre(&gpu, 0, 2)
        .expect("fit centre 0 through frame 2");
    assert!(sigmas[0].is_finite());
    assert_eq!(sigmas[1], 0.0);

    // take_trace drains any remaining queued reads so frame 4's cut flag is included.
    let trace = scene.take_trace();
    assert_eq!(scene.pending_reads_len_for_test(), 0);
    assert!(
        trace.cuts.contains(&(4, true)),
        "expected frame 4 cut in trace: {:?}",
        trace.cuts
    );
}

#[test]
fn gpu_scene_reading_two_channel_chroma_independent_sigmas_and_maps() {
    let gpu = test_gpu_client();
    let chroma_width = WIDTH / 2;
    let chroma_height = HEIGHT / 2;
    let subsampling = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };
    let shape = SceneShape {
        width: chroma_width,
        height: chroma_height,
        channels: 2,
        subsampling: LUMA_SUBSAMPLING,
        reach: REACH,
        delay: DELAY,
        bit_depth: 8,
        full_range: false,
    };

    let mut scene = SceneReading::new(&gpu, shape).expect("2-channel scene reading");
    scene.set_subsampling(subsampling);
    scene.write_map();
    scene.start_trace();

    assert_eq!(scene.limits(), (16.0, 240.0));

    let geometry = Geometry {
        width: WIDTH,
        height: HEIGHT,
        chroma: ChromaLayout::Yuv420,
        chroma_siting: ChromaSiting::Left,
        input: SampleFormat::F32,
        output: SampleFormat::F32,
        full_range: false,
    };
    let frames = 6_u64;
    let blocks = ColourBlocks::new(&gpu, geometry, frames as usize)
        .expect("colour blocks")
        .expect("yuv420 allocates colour blocks");
    scene.read_colour(blocks.source(ColourGrid::Chroma));

    let luma_grid = PassGrid::for_level(WIDTH, HEIGHT, &FINE);
    let align = device_align(&gpu);
    let luma_ctx = fine_motion_ctx(WIDTH, HEIGHT, 0, align);
    let flow_depth = (frames as u32) + 2;
    let flow_layout = FlowRingLayout::new(&luma_ctx, flow_depth, align);
    let flow_ring = FlowRing::new(&gpu, flow_layout).expect("flow ring");
    let flow_words = (flow_ring.flow_fwd.bytes() / WORD_BYTES) as usize;
    let flow_conf_words = (flow_ring.conf_fwd.bytes() / WORD_BYTES) as usize;
    let flow_flag_words = (flow_ring.flags.bytes() / WORD_BYTES) as usize;
    let zero_flow_fwd = gpu.upload(&vec![0.0_f32; flow_words]).expect("zero flow fwd");
    let zero_flow_bwd = gpu.upload(&vec![0.0_f32; flow_words]).expect("zero flow bwd");
    let one_conf_fwd = gpu.upload(&vec![1.0_f32; flow_conf_words]).expect("one conf fwd");
    let one_conf_bwd = gpu.upload(&vec![1.0_f32; flow_conf_words]).expect("one conf bwd");
    let zero_flags = gpu.upload(&vec![0_u32; flow_flag_words]).expect("zero flags");
    let flow_ring = FlowRing {
        flow_fwd: zero_flow_fwd,
        flow_bwd: zero_flow_bwd,
        conf_fwd: one_conf_fwd,
        conf_bwd: one_conf_bwd,
        flags: zero_flags,
        layout: flow_ring.layout,
    };

    let compose_scratch = ComposeScratch::new(&gpu, MAX_COMPOSE_STEPS).expect("compose scratch");
    let composed = ComposedSceneLags::new(&gpu, &luma_grid, align).expect("composed scene lags");

    let chroma_ctx = fine_motion_ctx(chroma_width, chroma_height, 0, align);
    let window_slots = LumaMotionRing::window_slots_for(REACH, 0);
    let luma_ring = LumaMotionRing::new(
        &gpu,
        &chroma_ctx,
        REACH,
        subsampling,
        window_slots,
        frames as u32,
        false,
    )
    .expect("luma motion ring");
    assert_eq!(luma_ring.subsampling(), subsampling);

    let pair_slots: Vec<(u64, u32)> = (1..frames)
        .map(|pair_frame| (pair_frame, (pair_frame % u64::from(flow_depth)) as u32))
        .collect();

    for frame in 0..frames {
        let seed = 500 + frame as u32 * 71;
        let luma_data = noisy_plane(WIDTH, HEIGHT, seed, 0.01);
        let cb_data = noisy_plane(chroma_width, chroma_height, seed + 13, 0.012);
        let cr_data = noisy_plane(chroma_width, chroma_height, seed + 29, 0.045);

        let gpu_y = gpu.upload_read_only(&luma_data).expect("gpu y");
        let gpu_cb = gpu.upload_read_only(&cb_data).expect("gpu cb");
        let gpu_cr = gpu.upload_read_only(&cr_data).expect("gpu cr");
        blocks
            .queue([&gpu_y, &gpu_cb, &gpu_cr], frame as u32)
            .expect("colour means");

        let mut interleaved = Vec::with_capacity(cb_data.len() * 2);
        for (&cb, &cr) in cb_data.iter().zip(&cr_data) {
            interleaved.push(cb);
            interleaved.push(cr);
        }
        let gpu_chroma = gpu.upload_read_only(&interleaved).expect("gpu chroma");
        scene
            .store_plane(&gpu, &gpu_chroma, 0, frame)
            .expect("store interleaved chroma plane");

        let held: Vec<i32> = if frame == 0 {
            Vec::new()
        } else if frame == 1 {
            vec![-1]
        } else {
            vec![-2, -1]
        };
        luma_ring.record_flow_frame(
            frame,
            frame,
            flow_ring.buffers(),
            pair_slots.clone(),
            luma_grid,
            held,
        );
        let shared = luma_ring
            .scene_pass_ring(frame)
            .expect("recorded pass frame must be readable");
        shared
            .compose_into(&gpu, &compose_scratch, &composed)
            .expect("compose shared scene pass");

        let scene_ring = PassRing {
            vectors: &composed.vectors,
            offsets: &composed.offsets,
            confidence: &composed.confidence,
            stats: &composed.stats,
            layout: &composed.layout,
        };
        let pair_stats = (frame > 0).then(|| {
            let offset = composed.layout.stats_offset(0, -1) as u64;
            let bytes = PAIR_STATS_WORDS * WORD_BYTES;
            composed.stats.range(offset, bytes)
        });
        scene
            .queue_frame_with_grid(
                &gpu,
                &scene_ring,
                &shared.vector_grid,
                0,
                frame,
                &shared.held,
                pair_stats,
            )
            .expect("queue 2-channel chroma frame");
    }

    let sigmas = scene
        .fit_centre(&gpu, 2, frames - 1)
        .expect("fit 2-channel chroma centre");
    assert!(
        sigmas[0].is_finite() && sigmas[0] > 0.0,
        "Cb sigma invalid: {}",
        sigmas[0]
    );
    assert!(
        sigmas[1].is_finite() && sigmas[1] > 0.0,
        "Cr sigma invalid: {}",
        sigmas[1]
    );
    assert!(
        sigmas[1] > sigmas[0] * 1.8,
        "Cr noise should read significantly higher than Cb: cb={} cr={}",
        sigmas[0],
        sigmas[1]
    );

    let sigma_words = gpu.read::<f32>(scene.sigma_buffer()).expect("read sigma buffer");
    assert_eq!(sigma_words.len(), 2);
    assert_eq!(sigma_words[0].to_bits(), sigmas[0].to_bits());
    assert_eq!(sigma_words[1].to_bits(), sigmas[1].to_bits());

    let cells = cell_map_len(chroma_width, chroma_height);
    let map = gpu.read::<f32>(scene.map()).expect("read 2-channel map");
    assert_eq!(map.len(), 2 * cells);
    let cb_map = &map[..cells];
    let cr_map = &map[cells..];
    assert!(cb_map.iter().all(|value| value.is_finite() && *value > 0.0));
    assert!(cr_map.iter().all(|value| value.is_finite() && *value > 0.0));

    let cb_mean = cb_map.iter().sum::<f32>() / cells as f32;
    let cr_mean = cr_map.iter().sum::<f32>() / cells as f32;
    assert!(
        cr_mean > cb_mean * 1.8,
        "Cr map should read significantly higher than Cb map: cb={cb_mean} cr={cr_mean}"
    );

    let trace = scene.take_trace();
    assert_eq!(trace.fits.len(), 1);
    assert_eq!(trace.fits[0].sigmas, sigmas);

    luma_ring.clear_readings();
    assert!(luma_ring.scene_pass_ring(0).is_none());
}

#[test]
fn first_frame_after_pair_cut_does_not_bleed_previous_scene_calm_baseline() {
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

    let gpu = test_gpu_client();
    let shape = SceneShape {
        width: 128,
        height: 128,
        channels: 1,
        subsampling: LUMA_SUBSAMPLING,
        reach: 2,
        delay: 12,
        bit_depth: 8,
        full_range: true,
    };
    let mut scene = SceneReading::new(&gpu, shape).expect("gpu scene reading");
    let readings_len = crate::noise::scene::cells::cell_readings_len(shape.width, shape.height);
    let fields = FIELDS as usize;

    let make_readings = |level: f32, motion: f32| {
        let mut readings = vec![0.0_f32; readings_len];
        for (idx, cell) in readings.chunks_exact_mut(fields).enumerate() {
            let luma = 30.0 + (idx % 190) as f32;
            cell[LEVEL as usize] = level;
            cell[SPATIAL_MID as usize] = level;
            cell[SPATIAL_FINE as usize] = level;
            cell[MOTION as usize] = motion;
            cell[CONF_MEAN as usize] = 1.0;
            cell[LUMA as usize] = luma;
            cell[LUMA_MIN as usize] = luma - 1.0;
            cell[LUMA_MAX as usize] = luma + 1.0;
            cell[CB as usize] = 128.0;
            cell[CR as usize] = 128.0;
            cell[LOOKS as usize] = 5.0;
        }

        readings
    };

    // Scene A (frames 0..=4): calm low-grain scene (sigma ~ 2.0 codes).
    let calm_low = make_readings(4.0, 0.0);
    for frame in 0..=4_u64 {
        let cut = (frame > 0).then_some(false);
        scene
            .record_for_test(&gpu, frame, &calm_low, cut)
            .expect("record scene A");
    }
    let scene_a_sigma = scene.fit_centre(&gpu, 2, 4).expect("fit scene A")[0] * 255.0;
    assert!(
        scene_a_sigma < 3.0,
        "scene A sigma {scene_a_sigma} should be near 2.0"
    );

    // Scene B (frame 5, PAIR_CUT = true): high-grain moving frame (sigma ~ 10.0, low calm_weight).
    let noisy_cut = make_readings(100.0, 12.0);
    scene
        .record_for_test(&gpu, 5, &noisy_cut, Some(true))
        .expect("record scene B cut");
    let scene_b_sigma = scene.fit_centre(&gpu, 5, 5).expect("fit scene B")[0] * 255.0;
    assert!(
        scene_b_sigma > 8.0,
        "first frame after PAIR_CUT must not be clamped to Scene A's calm baseline (~2.7), got {scene_b_sigma}"
    );
}

#[test]
fn chroma_prefetch_reuses_persistent_worker_threads() {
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

    let gpu = test_gpu_client();
    let radius = u64::from(NOISE_WINDOW_RADIUS);
    let shape = SceneShape {
        width: 128,
        height: 128,
        channels: 2,
        subsampling: Subsampling {
            shift_x: 1,
            shift_y: 1,
        },
        reach: 2,
        delay: NOISE_WINDOW_RADIUS + 4,
        bit_depth: 8,
        full_range: true,
    };
    let mut scene = SceneReading::new(&gpu, shape).expect("gpu 2-channel scene reading");
    let readings_len = crate::noise::scene::cells::cell_readings_len(shape.width, shape.height);
    let fields = FIELDS as usize;

    let make_channel = |level: f32| {
        let mut readings = vec![0.0_f32; readings_len];
        for (idx, cell) in readings.chunks_exact_mut(fields).enumerate() {
            let luma = 30.0 + (idx % 190) as f32;
            cell[LEVEL as usize] = level;
            cell[SPATIAL_MID as usize] = level;
            cell[SPATIAL_FINE as usize] = level;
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
    };

    let cb_readings = make_channel(4.0);
    let cr_readings = make_channel(16.0);
    let total_frames = radius + 4;
    for frame in 0..total_frames {
        let cut = (frame > 0).then_some(false);
        scene
            .record_channels_for_test(&gpu, frame, &[&cb_readings, &cr_readings], cut)
            .expect("record chroma frame");
    }

    // Fit centre 0 (schedules prefetch for centre 1), then fit centres 1 and 2 (both prefetch hits).
    let newest = total_frames - 1;
    let _ = scene.fit_centre(&gpu, 0, newest).expect("fit centre 0");
    let (_, _, worker_1) = scene.prefetched_for_test().expect("centre 1 prefetched");
    let helper_1 = scene
        .prefetch_helper_thread_id_for_test()
        .expect("persistent channel-1 helper thread exists");

    let _ = scene.fit_centre(&gpu, 1, newest).expect("fit centre 1");
    let (_, _, worker_2) = scene.prefetched_for_test().expect("centre 2 prefetched");
    let helper_2 = scene
        .prefetch_helper_thread_id_for_test()
        .expect("persistent channel-1 helper thread exists");

    let _ = scene.fit_centre(&gpu, 2, newest).expect("fit centre 2");

    assert_eq!(
        worker_1, worker_2,
        "primary prefetch worker thread must be reused"
    );
    assert_eq!(helper_1, helper_2, "channel-1 helper thread must be reused");
    assert_ne!(worker_1, helper_1, "channel-1 helper must run on its own thread");
    assert!(
        scene.prefetch_hits_for_test() >= 2,
        "expected >= 2 prefetch hits, got {}",
        scene.prefetch_hits_for_test()
    );
    assert_eq!(
        scene.stale_prefetch_discards_for_test(),
        0,
        "expected 0 stale prefetch discards"
    );
}

#[test]
fn scene_reading_reset_preserves_lifetime_prefetch_totals() {
    use crate::noise::scene::cells::cell_fields::{
        CONF_MEAN,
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

    let gpu = test_gpu_client();
    let shape = test_shape();
    let mut scene = SceneReading::new(&gpu, shape).expect("gpu scene reading");
    let readings_len = crate::noise::scene::cells::cell_readings_len(shape.width, shape.height);
    let mut readings = vec![0.0_f32; readings_len];
    let (cells, _) = readings.as_chunks_mut::<{ FIELDS as usize }>();
    for (idx, cell) in cells.iter_mut().enumerate() {
        let luma = 30.0 + (idx % 190) as f32;
        cell[LEVEL as usize] = 4.0;
        cell[SPATIAL_MID as usize] = 4.0;
        cell[SPATIAL_FINE as usize] = 4.0;
        cell[MOTION as usize] = 0.0;
        cell[CONF_MEAN as usize] = 1.0;
        cell[LUMA as usize] = luma;
        cell[LUMA_MIN as usize] = luma - 1.0;
        cell[LUMA_MAX as usize] = luma + 1.0;
        cell[LOOKS as usize] = 5.0;
    }

    let total_frames = u64::from(NOISE_WINDOW_RADIUS) + 4;
    for frame in 0..total_frames {
        let cut = (frame > 0).then_some(false);
        scene
            .record_for_test(&gpu, frame, &readings, cut)
            .expect("record frame");
    }

    let newest = total_frames - 1;
    let _ = scene.fit_centre(&gpu, 0, newest).expect("fit centre 0");
    let _ = scene.fit_centre(&gpu, 1, newest).expect("fit centre 1");
    let _ = scene.fit_centre(&gpu, 2, newest).expect("fit centre 2");

    let hits_before = scene.prefetch_hits_for_test();
    assert!(hits_before >= 2, "expected >= 2 hits, got {hits_before}");

    scene.reset();
    assert_eq!(
        scene.prefetch_hits_for_test(),
        0,
        "reset() must zero per-scene prefetch hits"
    );
    assert_eq!(
        scene.lifetime_prefetch_hits_for_test(),
        hits_before,
        "reset() must preserve lifetime prefetch hits"
    );
}
