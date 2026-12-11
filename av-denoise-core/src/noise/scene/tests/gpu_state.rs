use cubecl::prelude::*;

use crate::engine::{ChromaLayout, ChromaSiting, DevicePlane, Geometry, SampleFormat};
use crate::gpu::WORD_BYTES;
use crate::gpu::parity::{FieldBound, assert_fma_field_parity};
use crate::motion::pass::constants::STATS_CUT;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::{PAIR_STATS_WORDS, PassRing, RingLayout};
use crate::noise::NOISE_WINDOW_RADIUS;
use crate::noise::colour::{ColourBlocks, ColourGrid};
use crate::noise::gpu::colour_blocks::GpuColourBlocks;
use crate::noise::scene::gpu::GpuPassRing;
use crate::noise::scene::gpu_state::GpuSceneReading;
use crate::noise::scene::{SceneReading, SceneShape};
use crate::noise::tests::gpu::{cubecl_client, device_align, read_cubecl};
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
fn gpu_scene_reading_store_plane_and_fit_match_cubecl() {
    let gpu = test_gpu_client();
    let cube = cubecl_client();

    let shape = test_shape();
    let mut gpu_scene = GpuSceneReading::new(&gpu, shape).expect("gpu scene reading");
    let mut cube_scene = SceneReading::new(&cube, shape, RING_SLOTS);
    gpu_scene.write_map();
    cube_scene.write_map();
    gpu_scene.start_trace();
    cube_scene.start_trace();

    let geometry = test_geometry();
    let gpu_blocks = GpuColourBlocks::new(&gpu, geometry, STREAM_FRAMES as usize)
        .expect("gpu colour blocks")
        .expect("yuv420 allocates colour blocks");
    let cube_blocks = ColourBlocks::new(&cube, geometry, STREAM_FRAMES as usize).expect("cube colour blocks");
    gpu_scene.read_colour(gpu_blocks.source(ColourGrid::Luma));
    cube_scene.read_colour(cube_blocks.source(ColourGrid::Luma));

    let grid = PassGrid::for_level(WIDTH, HEIGHT, &FINE);
    let gpu_layout = RingLayout::new(&grid, REACH, RING_SLOTS, device_align(&gpu));
    let cube_ring = PassRing::new(&cube, grid, REACH, RING_SLOTS);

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
    let gpu_ring = GpuPassRing {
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
    let cube_no_cut = cube.create_from_slice(u32::as_bytes(&no_cut_words));
    let cube_cut = cube.create_from_slice(u32::as_bytes(&cut_words));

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

        let cube_y = cube.create_from_slice(f32::as_bytes(&luma_data));
        let cube_cb = cube.create_from_slice(f32::as_bytes(&cb_data));
        let cube_cr = cube.create_from_slice(f32::as_bytes(&cr_data));
        let cube_planes = [
            DevicePlane::new(&cube_y, WIDTH, HEIGHT),
            DevicePlane::new(&cube_cb, WIDTH / 2, HEIGHT / 2),
            DevicePlane::new(&cube_cr, WIDTH / 2, HEIGHT / 2),
        ];
        cube_blocks.queue(&cube_planes, frame as u32);
        luma_frames.push(luma_data);
    }

    for frame in 0..STREAM_FRAMES {
        let ring_slot = (frame as usize) % ring_capacity;
        let offset = (ring_slot * frame_pixels) as u32;
        let start = ring_slot * frame_pixels;
        input_ring_host[start..start + frame_pixels].copy_from_slice(&luma_frames[frame as usize]);

        let gpu_input_ring = gpu.upload_read_only(&input_ring_host).expect("gpu input ring");
        let cube_input_ring = cube.create_from_slice(f32::as_bytes(&input_ring_host));

        gpu_scene
            .store_plane(&gpu, &gpu_input_ring, offset, frame)
            .expect("gpu store_plane");
        cube_scene.store_plane(&cube, &cube_input_ring, input_ring_host.len(), offset, frame);

        let held: Vec<i32> = if frame == 0 {
            Vec::new()
        } else if frame == 1 {
            vec![-1]
        } else {
            vec![-2, -1]
        };

        let (gpu_pair, cube_pair) = if frame == 0 {
            (None, None)
        } else if frame == CUT_FRAME {
            (Some(gpu_cut.whole()), Some(&cube_cut))
        } else {
            (Some(gpu_no_cut.whole()), Some(&cube_no_cut))
        };

        gpu_scene
            .queue_frame(&gpu, &gpu_ring, 0, frame, &held, gpu_pair)
            .expect("gpu queue_frame");
        cube_scene
            .queue_frame(&cube, &cube_ring, 0, frame, &held, cube_pair)
            .expect("cube queue_frame");
    }

    let newest = STREAM_FRAMES - 1;
    for centre in 0..STREAM_FRAMES {
        let gpu_sigma = gpu_scene
            .fit_centre(&gpu, centre, newest)
            .expect("gpu fit_centre");
        let cube_sigma = cube_scene
            .fit_centre(&cube, centre, newest)
            .expect("cube fit_centre");

        let diff = (gpu_sigma - cube_sigma).abs();
        assert!(
            diff <= 1.0e-4,
            "frame {centre} sigma mismatch: gpu={gpu_sigma} cube={cube_sigma} diff={diff}"
        );

        let gpu_refit = gpu_scene.fit_centre(&gpu, centre, newest).expect("gpu refit");
        assert_eq!(gpu_refit.to_bits(), gpu_sigma.to_bits());

        let gpu_sigma_word = gpu.read::<f32>(gpu_scene.sigma_buffer()).expect("gpu sigma buf");
        assert_eq!(gpu_sigma_word[0].to_bits(), gpu_sigma.to_bits());

        let gpu_map = gpu.read::<f32>(gpu_scene.map()).expect("gpu map");
        let cube_map = read_cubecl(&cube, cube_scene.map().clone());
        let bounds = vec![FieldBound::with_floor(1.0e-3, 1.0e-4); cube_map.len()];
        assert_fma_field_parity(gpu.api(), "scene predicted map", &cube_map, &gpu_map, &bounds);
    }

    let gpu_trace = gpu_scene.take_trace();
    let cube_trace = cube_scene.take_trace();
    assert_eq!(gpu_trace.cuts, cube_trace.cuts);
    assert_eq!(gpu_trace.fits.len(), cube_trace.fits.len());
    for (gpu_fit, cube_fit) in gpu_trace.fits.iter().zip(&cube_trace.fits) {
        assert_eq!(gpu_fit.centre, cube_fit.centre);
        assert!((gpu_fit.sigma - cube_fit.sigma).abs() <= 1.0e-4);
        assert_eq!(gpu_fit.map.is_some(), cube_fit.map.is_some());
    }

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
    let mut scene = GpuSceneReading::new(&gpu, shape).expect("gpu scene reading");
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
