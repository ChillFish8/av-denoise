use cubecl::prelude::*;

use super::{assert_same_bits, cubecl_client, device_align, read_cubecl};
use crate::engine::align::StorageAlign;
use crate::engine::{ChromaLayout, ChromaSiting, DevicePlane, Geometry, SampleFormat};
use crate::gpu::GpuApi;
use crate::gpu::parity::{FieldBound, assert_fma_field_parity};
use crate::motion::pass::constants::STATS_CUT;
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::noise::colour::{ColourBlocks, ColourGrid};
use crate::noise::derived::{DERIVED_WORDS, DerivedValues};
use crate::noise::fold::{FoldSettings, NoiseSettings};
use crate::noise::gpu::colour_blocks::{GpuColourBlocks, GpuColourGainInputs};
use crate::noise::gpu::grain_autocov::launch_grain_autocov as gpu_launch_grain_autocov;
use crate::noise::gpu::state::GpuNoiseState;
use crate::noise::grain_autocov::{GRAIN_AUTOCOV_WORDS, grain_lag_weights, launch_grain_autocov};
use crate::noise::history::WindowBounds;
use crate::noise::state::{NoiseShape, NoiseState, ReadingSettings};
use crate::noise::tests::fold_reference::{COEFFICIENTS, CONSUMER};
use crate::noise::tests::frames::{Plane, synthetic_frame};
use crate::testing::test_gpu_client;

const WIDTH: u32 = 256;
const HEIGHT: u32 = 192;
const FRAMES: u32 = 5;
const STREAM_LEN: u32 = 12;
const CUT_FRAME: u32 = 6;
const OFFSET_RADIUS: u32 = 3;

fn luma_shape(align: StorageAlign) -> NoiseShape {
    NoiseShape {
        width: WIDTH,
        height: HEIGHT,
        channels: 1,
        frames: FRAMES,
        ring_radius: FRAMES / 2,
        temporal: true,
        align,
    }
}

fn chroma_shape(align: StorageAlign) -> NoiseShape {
    NoiseShape {
        width: WIDTH / 2,
        height: HEIGHT / 2,
        channels: 2,
        frames: FRAMES,
        ring_radius: FRAMES / 2,
        temporal: true,
        align,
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

fn test_settings(frame_spectrum: bool) -> NoiseSettings {
    NoiseSettings {
        reading: ReadingSettings { frame_spectrum },
        fold: FoldSettings {
            sigma_scale: 1.0,
            consumer: CONSUMER,
            coefficients: COEFFICIENTS,
            offset_tables: Some(OFFSET_RADIUS),
            spectrum: frame_spectrum,
        },
    }
}

fn assert_snapshot_parity(api: GpuApi, label: &str, cube_snap: &[f32], gpu_snap: &[f32]) {
    let bounds = vec![FieldBound::with_floor(5.0e-3, 1.0e-5); cube_snap.len()];
    assert_fma_field_parity(api, label, cube_snap, gpu_snap, &bounds);
}

#[test]
fn gpu_noise_state_fixed_and_set_fixed_match_cubecl() {
    let gpu = test_gpu_client();
    let cube = cubecl_client();

    let gpu_shape = luma_shape(device_align(&gpu));
    let cube_shape = luma_shape(StorageAlign::from_client(&cube));

    let initial = DerivedValues {
        sigma: [0.02, 0.0],
        noise_offset: 0.0004,
        input_noise_offset: 0.0005,
        ..DerivedValues::default()
    };
    let mut gpu_state =
        GpuNoiseState::fixed(&gpu, gpu_shape, initial, Some(OFFSET_RADIUS)).expect("fixed gpu noise state");
    let mut cube_state = NoiseState::fixed(&cube, cube_shape, initial, Some(OFFSET_RADIUS));

    assert!(!gpu_state.is_measured());
    assert_eq!(gpu_state.stream_frame_count(), 0);
    assert!(gpu_state.reading_history().is_none());

    let gpu_snap = gpu_state.snapshot().expect("gpu snapshot");
    let cube_snap = cube_state.snapshot().expect("cube snapshot");
    assert_eq!(gpu_snap, cube_snap);

    let updated = DerivedValues {
        sigma: [0.05, 0.0],
        noise_offset: 0.0025,
        input_noise_offset: 0.003,
        ..DerivedValues::default()
    };
    gpu_state.set_fixed(updated).expect("set_fixed gpu");
    cube_state.set_fixed(updated);

    let gpu_snap = gpu_state.snapshot().expect("gpu snapshot after update");
    let cube_snap = cube_state.snapshot().expect("cube snapshot after update");
    assert_eq!(gpu_snap, cube_snap);

    let gpu_spatial = gpu
        .read::<f32>(gpu_state.spatial_offsets().expect("gpu spatial"))
        .expect("read gpu spatial");
    let cube_spatial_handle = cube_state.spatial_offsets().expect("cube spatial").clone();
    let cube_spatial = read_cubecl(&cube, cube_spatial_handle);
    assert_same_bits("fixed spatial offsets", &cube_spatial, &gpu_spatial);

    let gpu_pilot = gpu
        .read::<f32>(gpu_state.pilot_offsets().expect("gpu pilot"))
        .expect("read gpu pilot");
    let cube_pilot_handle = cube_state.pilot_offsets().expect("cube pilot").clone();
    let cube_pilot = read_cubecl(&cube, cube_pilot_handle);
    assert_same_bits("fixed pilot offsets", &cube_pilot, &gpu_pilot);

    let mut new_settings = gpu_state.settings();
    new_settings.fold.offset_tables = Some(2);
    gpu_state.set_settings(new_settings).expect("set_settings");
    assert_eq!(gpu_state.settings().fold.offset_tables, Some(2));
}

#[test]
fn gpu_noise_state_luma_stream_matches_cubecl() {
    let gpu = test_gpu_client();
    let cube = cubecl_client();

    let gpu_shape = luma_shape(device_align(&gpu));
    let cube_shape = luma_shape(StorageAlign::from_client(&cube));
    let settings = test_settings(true);
    let initial = DerivedValues::default();

    let mut gpu_state = GpuNoiseState::new(&gpu, gpu_shape, settings, initial).expect("gpu luma noise state");
    let mut cube_state = NoiseState::new(&cube, cube_shape, settings, initial);

    let geometry = test_geometry();
    let gpu_blocks = GpuColourBlocks::new(&gpu, geometry, FRAMES as usize)
        .expect("gpu colour blocks")
        .expect("yuv420 allocates colour blocks");
    let cube_blocks = ColourBlocks::new(&cube, geometry, FRAMES as usize).expect("cube colour blocks");
    gpu_state
        .measure_colour(gpu_blocks.source(ColourGrid::Luma))
        .expect("measure gpu colour");
    cube_state.measure_colour(cube_blocks.source(ColourGrid::Luma));

    let luma_plane = Plane::luma(WIDTH, HEIGHT);
    let cb_plane = Plane::luma(WIDTH / 2, HEIGHT / 2);
    let mut ring_host = vec![0.0_f32; luma_plane.frame_len() * FRAMES as usize];

    let no_cut_words = [0_u32; PAIR_STATS_WORDS as usize];
    let mut cut_words = [0_u32; PAIR_STATS_WORDS as usize];
    cut_words[STATS_CUT as usize] = 1;

    let gpu_no_cut = gpu.upload_read_only(&no_cut_words).expect("upload no cut");
    let gpu_cut = gpu.upload_read_only(&cut_words).expect("upload cut");
    let cube_no_cut = cube.create_from_slice(u32::as_bytes(&no_cut_words));
    let cube_cut = cube.create_from_slice(u32::as_bytes(&cut_words));

    for frame in 0..STREAM_LEN {
        let slot = frame % FRAMES;
        let seed = if frame < CUT_FRAME { 300 } else { 900 };
        let luma_data = synthetic_frame(luma_plane, seed, frame);
        let cb_data = synthetic_frame(cb_plane, seed + 200, frame);
        let cr_data = synthetic_frame(cb_plane, seed + 400, frame);

        let start = slot as usize * luma_plane.frame_len();
        let end = start + luma_plane.frame_len();
        ring_host[start..end].copy_from_slice(&luma_data);

        let gpu_ring = gpu.upload_read_only(&ring_host).expect("upload gpu ring");
        let cube_ring = cube.create_from_slice(f32::as_bytes(&ring_host));

        let gpu_y = gpu.upload_read_only(&luma_data).expect("upload gpu y");
        let gpu_cb = gpu.upload_read_only(&cb_data).expect("upload gpu cb");
        let gpu_cr = gpu.upload_read_only(&cr_data).expect("upload gpu cr");
        gpu_blocks
            .queue([&gpu_y, &gpu_cb, &gpu_cr], frame)
            .expect("queue gpu colour means");

        let cube_y = cube.create_from_slice(f32::as_bytes(&luma_data));
        let cube_cb = cube.create_from_slice(f32::as_bytes(&cb_data));
        let cube_cr = cube.create_from_slice(f32::as_bytes(&cr_data));
        let cube_planes = [
            DevicePlane::new(&cube_y, WIDTH, HEIGHT),
            DevicePlane::new(&cube_cb, WIDTH / 2, HEIGHT / 2),
            DevicePlane::new(&cube_cr, WIDTH / 2, HEIGHT / 2),
        ];
        cube_blocks.queue(&cube_planes, frame);

        if frame == 0 {
            gpu_state
                .queue_lone_stats(&gpu_ring, slot)
                .expect("gpu lone stats");
            cube_state
                .queue_lone_stats(&cube_ring, slot)
                .expect("cube lone stats");
        } else {
            let previous = (frame - 1) % FRAMES;
            gpu_state
                .queue_still_stats(&gpu_ring, slot, previous)
                .expect("gpu still stats");
            cube_state
                .queue_still_stats(&cube_ring, slot, previous)
                .expect("cube still stats");

            let (gpu_stats, cube_stats) = if frame == CUT_FRAME {
                (&gpu_cut, &cube_cut)
            } else {
                (&gpu_no_cut, &cube_no_cut)
            };
            gpu_state
                .queue_cut_gate(slot, gpu_stats, STATS_CUT)
                .expect("gpu cut gate");
            cube_state.queue_cut_gate(slot, cube_stats, STATS_CUT);
        }

        gpu_state.queue_reading(slot).expect("gpu reading");
        cube_state.queue_reading(slot).expect("cube reading");

        gpu_state
            .queue_colour_cells(slot, frame)
            .expect("gpu colour cells");
        cube_state
            .queue_colour_cells(slot, frame)
            .expect("cube colour cells");

        gpu_state.record_reading(slot, frame).expect("gpu record reading");
        cube_state.record_reading(slot, frame);
    }

    assert_eq!(gpu_state.stream_frame_count(), STREAM_LEN);
    assert_eq!(cube_state.stream_frame_count(), STREAM_LEN);

    let bounds = WindowBounds::around(STREAM_LEN - 2, STREAM_LEN - 1);
    gpu_state.queue_window_fold(bounds).expect("gpu window fold");
    cube_state.queue_window_fold(bounds).expect("cube window fold");

    let gpu_snap = gpu_state.snapshot().expect("gpu snapshot");
    let cube_snap = cube_state.snapshot().expect("cube snapshot");
    assert_eq!(gpu_snap.median.is_some(), cube_snap.median.is_some());
    assert_eq!(gpu_snap.rho.is_some(), cube_snap.rho.is_some());
    assert_snapshot_parity(
        gpu.api(),
        "luma derived words",
        &cube_snap.derived.to_words(),
        &gpu_snap.derived.to_words(),
    );

    let weights = grain_lag_weights();
    let gpu_weights = gpu.upload_read_only(&weights).expect("upload gpu weights");
    let gpu_table = gpu
        .alloc(u64::from(GRAIN_AUTOCOV_WORDS) * 4)
        .expect("alloc gpu autocov");
    gpu_launch_grain_autocov(
        &gpu,
        gpu_state.reading_history().expect("gpu history"),
        gpu_state.derived(),
        &gpu_weights,
        &gpu_table,
        STREAM_LEN - 2,
    )
    .expect("gpu grain autocov");

    let cube_weights = cube.create_from_slice(f32::as_bytes(&weights));
    let cube_table = cube.empty(GRAIN_AUTOCOV_WORDS as usize * size_of::<f32>());
    launch_grain_autocov(
        &cube,
        cube_state.reading_history().expect("cube history"),
        cube_state.derived(),
        &cube_weights,
        &cube_table,
        STREAM_LEN - 2,
    );

    let gpu_autocov = gpu.read::<f32>(&gpu_table).expect("read gpu autocov");
    let cube_autocov = read_cubecl(&cube, cube_table);
    let autocov_bounds = vec![FieldBound::with_floor(5.0e-3, 1.0e-5); cube_autocov.len()];
    assert_fma_field_parity(
        gpu.api(),
        "grain autocov",
        &cube_autocov,
        &gpu_autocov,
        &autocov_bounds,
    );

    gpu_state.queue_scene_fold(bounds, 0.035).expect("gpu scene fold");
    cube_state
        .queue_scene_fold(bounds, 0.035)
        .expect("cube scene fold");
    let gpu_scene_derived = gpu.read::<f32>(gpu_state.derived()).expect("gpu derived");
    let cube_scene_derived = read_cubecl(&cube, cube_state.derived().clone());
    assert_eq!(gpu_scene_derived.len(), DERIVED_WORDS as usize);
    assert_snapshot_parity(
        gpu.api(),
        "luma scene derived",
        &cube_scene_derived,
        &gpu_scene_derived,
    );

    gpu_state.reset_stream();
    assert_eq!(gpu_state.stream_frame_count(), 0);
}

#[test]
fn gpu_noise_state_chroma_colour_gains_match_cubecl() {
    let gpu = test_gpu_client();
    let cube = cubecl_client();

    let gpu_shape = chroma_shape(device_align(&gpu));
    let cube_shape = chroma_shape(StorageAlign::from_client(&cube));
    let settings = test_settings(false);
    let initial = DerivedValues::default();

    let mut gpu_state =
        GpuNoiseState::new(&gpu, gpu_shape, settings, initial).expect("gpu chroma noise state");
    let mut cube_state = NoiseState::new(&cube, cube_shape, settings, initial);

    let geometry = test_geometry();
    let gpu_blocks = GpuColourBlocks::new(&gpu, geometry, FRAMES as usize)
        .expect("gpu colour blocks")
        .expect("yuv420 allocates colour blocks");
    let cube_blocks = ColourBlocks::new(&cube, geometry, FRAMES as usize).expect("cube colour blocks");
    gpu_state
        .measure_colour(gpu_blocks.source(ColourGrid::Chroma))
        .expect("measure gpu chroma colour");
    cube_state.measure_colour(cube_blocks.source(ColourGrid::Chroma));

    let luma_plane = Plane::luma(WIDTH, HEIGHT);
    let chroma_plane = Plane::chroma(WIDTH / 2, HEIGHT / 2);
    let single_chroma = Plane::luma(WIDTH / 2, HEIGHT / 2);
    let mut ring_host = vec![0.0_f32; chroma_plane.frame_len() * FRAMES as usize];

    for frame in 0..5_u32 {
        let slot = frame % FRAMES;
        let luma_data = synthetic_frame(luma_plane, 100, frame);
        let cb_data = synthetic_frame(single_chroma, 200, frame);
        let cr_data = synthetic_frame(single_chroma, 400, frame);

        let mut interleaved = Vec::with_capacity(chroma_plane.frame_len());
        for (&cb, &cr) in cb_data.iter().zip(&cr_data) {
            interleaved.push(cb);
            interleaved.push(cr);
        }

        let start = slot as usize * chroma_plane.frame_len();
        let end = start + chroma_plane.frame_len();
        ring_host[start..end].copy_from_slice(&interleaved);

        let gpu_ring = gpu.upload_read_only(&ring_host).expect("upload gpu chroma ring");
        let cube_ring = cube.create_from_slice(f32::as_bytes(&ring_host));

        let gpu_y = gpu.upload_read_only(&luma_data).expect("upload gpu y");
        let gpu_cb = gpu.upload_read_only(&cb_data).expect("upload gpu cb");
        let gpu_cr = gpu.upload_read_only(&cr_data).expect("upload gpu cr");
        gpu_blocks
            .queue([&gpu_y, &gpu_cb, &gpu_cr], frame)
            .expect("queue gpu colour means");

        let cube_y = cube.create_from_slice(f32::as_bytes(&luma_data));
        let cube_cb = cube.create_from_slice(f32::as_bytes(&cb_data));
        let cube_cr = cube.create_from_slice(f32::as_bytes(&cr_data));
        let cube_planes = [
            DevicePlane::new(&cube_y, WIDTH, HEIGHT),
            DevicePlane::new(&cube_cb, WIDTH / 2, HEIGHT / 2),
            DevicePlane::new(&cube_cr, WIDTH / 2, HEIGHT / 2),
        ];
        cube_blocks.queue(&cube_planes, frame);

        if frame == 0 {
            gpu_state
                .queue_lone_stats(&gpu_ring, slot)
                .expect("gpu lone stats");
            cube_state
                .queue_lone_stats(&cube_ring, slot)
                .expect("cube lone stats");
        } else {
            let previous = (frame - 1) % FRAMES;
            gpu_state
                .queue_still_stats(&gpu_ring, slot, previous)
                .expect("gpu still stats");
            cube_state
                .queue_still_stats(&cube_ring, slot, previous)
                .expect("cube still stats");
        }

        gpu_state.queue_reading(slot).expect("gpu chroma reading");
        cube_state.queue_reading(slot).expect("cube chroma reading");
        gpu_state
            .queue_colour_cells(slot, frame)
            .expect("gpu chroma colour cells");
        cube_state
            .queue_colour_cells(slot, frame)
            .expect("cube chroma colour cells");
        gpu_state
            .record_reading(slot, frame)
            .expect("gpu record chroma reading");
        cube_state.record_reading(slot, frame);
    }

    let bounds = WindowBounds::around(2, 4);
    gpu_state
        .queue_window_fold(bounds)
        .expect("gpu chroma window fold");
    cube_state
        .queue_window_fold(bounds)
        .expect("cube chroma window fold");

    let gpu_gains = gpu
        .read::<f32>(gpu_state.colour_gains().expect("gpu chroma gains"))
        .expect("read gpu chroma gains");
    let cube_gains_handle = cube_state.colour_gains().expect("cube chroma gains").clone();
    let cube_gains = read_cubecl(&cube, cube_gains_handle);
    let gain_bounds = vec![FieldBound::with_floor(2.0e-5, 1.0e-5); cube_gains.len()];
    assert_fma_field_parity(
        gpu.api(),
        "chroma colour gains",
        &cube_gains,
        &gpu_gains,
        &gain_bounds,
    );

    let gain_inputs = gpu_state
        .colour_gain_inputs(4)
        .expect("gain inputs")
        .expect("chroma has gain inputs");
    assert_eq!(gain_inputs.gains_len, gpu_gains.len());
    assert!(gain_inputs.gains.bytes() > 0);
    assert!(gain_inputs.means.bytes() > 0);
    assert!(gain_inputs.means_len > 0);
    assert!(gain_inputs.scale > 0.0);
    assert!(gpu_state.colour_cells().is_some());
    assert!(gpu_state.colour_fit().is_some());

    let unread = GpuColourGainInputs::unread(gpu.dummy_buffer());
    assert_eq!(unread.gains_len, 1);
    assert_eq!(unread.means_len, 1);
    assert_eq!(unread.scale, 0.0);

    gpu_blocks.clear();
    assert!(gpu_blocks.read(ColourGrid::Chroma, 4).is_none());
}
