use crate::engine::{ChromaLayout, ChromaSiting, Geometry, SampleFormat};
use crate::gpu::WORD_BYTES;
use crate::motion::pass::constants::STATS_CUT;
use crate::motion::pass::grid::PassGrid;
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

fn test_shape() -> SceneShape {
    SceneShape {
        width: WIDTH,
        height: HEIGHT,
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
    let gpu_stats = gpu
        .upload_read_only(&vec![0_u32; stats_words])
        .expect("gpu stats");
    let gpu_ring = PassRing {
        vectors: &gpu_vectors,
        offsets: &gpu_offsets,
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
        let gpu_sigma = gpu_scene
            .fit_centre(&gpu, centre, newest)
            .expect("gpu fit_centre");
        assert!(
            gpu_sigma.is_finite() && gpu_sigma > 0.0,
            "frame {centre} sigma invalid: {gpu_sigma}"
        );

        let gpu_refit = gpu_scene.fit_centre(&gpu, centre, newest).expect("gpu refit");
        assert_eq!(gpu_refit.to_bits(), gpu_sigma.to_bits());

        let gpu_sigma_word = gpu.read::<f32>(gpu_scene.sigma_buffer()).expect("gpu sigma buf");
        assert_eq!(gpu_sigma_word[0].to_bits(), gpu_sigma.to_bits());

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
        }
        readings
    };

    let low = make_readings(4.0);
    let high = make_readings(25.0);
    scene.record_for_test(&gpu, 0, &low, None).expect("record 0");
    scene
        .record_for_test(&gpu, 1, &high, Some(true))
        .expect("record 1");

    let _ = scene.fit_centre(&gpu, 0, 1).expect("fit 0");
    let _ = scene.fit_centre(&gpu, 1, 1).expect("fit 1");

    let trace = scene.take_trace();
    assert_eq!(trace.fits.len(), 2);

    let map0 = trace.fits[0].map.as_ref().expect("trace 0 map");
    let map1 = trace.fits[1].map.as_ref().expect("trace 1 map");
    assert_ne!(format!("{map0:?}"), format!("{map1:?}"));

    let host_map0 = gpu.read::<f32>(map0).expect("read map 0");
    let host_map1 = gpu.read::<f32>(map1).expect("read map 1");
    assert!(
        host_map0.iter().all(|&value| (value - 2.0).abs() < 1.0e-4),
        "first traced map was overwritten: {:?}",
        &host_map0[..4]
    );
    assert!(
        host_map1.iter().all(|&value| (value - 5.0).abs() < 1.0e-4),
        "second traced map unexpected: {:?}",
        &host_map1[..4]
    );
}

#[test]
fn gpu_scene_reading_reuses_map_buffer_when_untraced() {
    let gpu = test_gpu_client();
    let shape = SceneShape {
        width: 64,
        height: 64,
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
    let _ = scene.fit_centre(&gpu, 0, 1).expect("fit 0");
    let first_id = format!("{:?}", scene.map());
    let first_map = gpu.read::<f32>(scene.map()).expect("read map 0");

    let _ = scene.fit_centre(&gpu, 1, 1).expect("fit 1");
    let second_id = format!("{:?}", scene.map());
    let second_map = gpu.read::<f32>(scene.map()).expect("read map 1");

    assert_eq!(initial_id, first_id, "untraced fit should reuse self.map");
    assert_eq!(first_id, second_id, "untraced refit should reuse self.map");
    assert!(first_map.iter().all(|&value| (value - 2.0).abs() < 1.0e-4));
    assert!(second_map.iter().all(|&value| (value - 5.0).abs() < 1.0e-4));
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
    let stats = gpu
        .upload_read_only(&vec![0_u32; stats_words])
        .expect("gpu stats");
    let ring = PassRing {
        vectors: &vectors,
        offsets: &offsets,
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

    let prefetched = scene
        .prefetched_for_test()
        .expect("steady-state queue_frame should prefetch centre 0");
    assert_eq!((prefetched.0, prefetched.1), (0, radius));

    let sigma = scene.fit_centre(&gpu, 0, radius).expect("fit centre 0");
    assert!(sigma.is_finite());

    // Re-queueing frame == radius when (0, radius) is already fitted must not launch a redundant prefetch.
    scene
        .queue_frame(&gpu, &ring, 0, radius, &[], Some(gpu_no_cut.whole()))
        .expect("re-queue frame");
    assert!(
        scene.prefetched_for_test().is_none(),
        "already-fitted window must not be prefetched again"
    );
}
