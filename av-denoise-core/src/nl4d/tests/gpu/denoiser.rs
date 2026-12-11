use cubecl::prelude::*;

use crate::engine::{DevicePlane, PassEngine, PassGeometry, SampleFormat};
use crate::gpu::parity::{cubecl_client, read_cubecl};
use crate::gpu::{Device, GpuBuffer, GpuClient, OpenOptions};
use crate::motion::gpu::luma_ring::GpuLumaMotionRing;
use crate::motion::gpu::shared::{GpuModelRing, GpuSharedMotion};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::{LumaMotionRing, ModelRing, RingRole, SharedMotion, Subsampling};
use crate::nl4d::gpu::engine::GpuNl4d;
use crate::nl4d::grain::GrainChunk;
use crate::nl4d::{Nl4d, Nl4dOptions};
use crate::nlmeans::ChannelMode;
use crate::nlmeans::denoiser::lookahead_frames;
use crate::testing::test_gpu_client;
use crate::tune::{EngineKernels, GpuEngineKernels, PipelineProfile, diff_plane};

/// Minimum PSNR in dB for full nl4d denoiser parity against CubeCL.
const PARITY_MIN_PSNR_DB: f64 = 65.0;

/// Largest per-sample absolute difference allowed for full nl4d denoiser parity against CubeCL.
const PARITY_MAX_ABS: f32 = 1.0e-2;

/// Builds a deterministic noisy f32 plane of `width` by `height` with gentle spatial structure.
fn synthetic_plane(width: u32, height: u32, frame: u32, base: f32, noise_amp: f32, seed: u32) -> Vec<f32> {
    let pixels = (width * height) as usize;
    let mut plane = Vec::with_capacity(pixels);

    for y in 0..height {
        for x in 0..width {
            let shifted_x = (x + frame) as f32 / width as f32;
            let shifted_y = y as f32 / height as f32;
            let gradient = 0.25 * shifted_x + 0.15 * shifted_y;

            let mut hash = ((frame * 73_856_093) ^ (y * 19_349_663) ^ (x * 83_492_791) ^ seed)
                .wrapping_mul(2_654_435_761);
            hash ^= hash >> 15;
            hash = hash.wrapping_mul(0x85eb_ca6b);
            hash ^= hash >> 13;
            let noise = (hash as f32 / u32::MAX as f32 - 0.5) * 2.0 * noise_amp;

            let value = (base + gradient + noise).clamp(0.0, 1.0);
            plane.push(value);
        }
    }

    plane
}

/// Builds a sequence of f32 planes for a stream of `count` frames.
fn synthetic_stream(
    width: u32,
    height: u32,
    channels: ChannelMode,
    count: u32,
    noise_amp: f32,
) -> Vec<Vec<Vec<f32>>> {
    let plane_count = channels.count();
    let mut frames = Vec::with_capacity(count as usize);

    for frame in 0..count {
        let mut planes = Vec::with_capacity(plane_count as usize);
        for channel in 0..plane_count {
            let base = if channels == ChannelMode::Luma { 0.35 } else { 0.0 };
            let seed = 0x51a7_u32.wrapping_add(channel * 0x9e37);
            let mut data = synthetic_plane(width, height, frame, base, noise_amp, seed);
            if channels == ChannelMode::Chroma {
                for sample in &mut data {
                    *sample -= 0.5;
                }
            }

            planes.push(data);
        }

        frames.push(planes);
    }

    frames
}

/// Builds a stream with an abrupt scene cut at `cut_frame`.
fn synthetic_cut_stream(
    width: u32,
    height: u32,
    count: u32,
    cut_frame: u32,
    noise_amp: f32,
) -> Vec<Vec<Vec<f32>>> {
    let mut frames = Vec::with_capacity(count as usize);
    for frame in 0..count {
        let (base, seed) = if frame < cut_frame {
            (0.25, 0x1234_u32)
        } else {
            (0.65, 0x9876_u32)
        };
        let plane = synthetic_plane(width, height, frame, base, noise_amp, seed);
        frames.push(vec![plane]);
    }

    frames
}

fn upload_cubecl_planes(client: &Client, planes: &[Vec<f32>]) -> Vec<cubecl::server::Handle> {
    planes
        .iter()
        .map(|plane| {
            let bytes = f32::as_bytes(plane);
            client.create_from_slice(bytes)
        })
        .collect()
}

fn upload_gpu_planes(client: &GpuClient, planes: &[Vec<f32>]) -> Vec<GpuBuffer> {
    planes
        .iter()
        .map(|plane| client.upload(plane).expect("upload gpu plane"))
        .collect()
}

fn alloc_gpu_outputs(client: &GpuClient, geometry: PassGeometry) -> Vec<GpuBuffer> {
    let bytes = geometry.output.plane_bytes(geometry.pixels());
    let count = geometry.channels.count() as usize;

    (0..count)
        .map(|_| client.alloc(bytes).expect("alloc gpu output"))
        .collect()
}

struct StreamOutputs {
    frames: Vec<Vec<Vec<f32>>>,
    grain: Vec<GrainChunk>,
}

fn run_cubecl_nl4d(
    client: &Client,
    options: Nl4dOptions,
    geometry: PassGeometry,
    profile: PipelineProfile,
    context_frames: &[Vec<Vec<f32>>],
    frames: &[Vec<Vec<f32>>],
    motion: Option<SharedMotion>,
) -> StreamOutputs {
    let kernels = EngineKernels {
        profile,
        ..EngineKernels::default()
    };
    let mut engine =
        Nl4d::with_kernels(client, options, geometry, kernels, motion, false).expect("build cubecl nl4d");
    let plane_bytes = geometry.output.plane_bytes(geometry.pixels()) as usize;
    let plane_count = geometry.channels.count() as usize;
    let mut outputs = Vec::new();

    for frame in context_frames {
        let handles = upload_cubecl_planes(client, frame);
        let planes: Vec<DevicePlane<'_>> = handles
            .iter()
            .map(|handle| DevicePlane::new(handle, geometry.width, geometry.height))
            .collect();
        engine.push_context(&planes).expect("cubecl push_context");
    }

    for frame in frames {
        let handles = upload_cubecl_planes(client, frame);
        let planes: Vec<DevicePlane<'_>> = handles
            .iter()
            .map(|handle| DevicePlane::new(handle, geometry.width, geometry.height))
            .collect();
        let ready = engine.push(&planes).expect("cubecl push");
        for _ in 0..ready {
            let out_handles: Vec<_> = (0..plane_count).map(|_| client.empty(plane_bytes)).collect();
            let out_planes: Vec<DevicePlane<'_>> = out_handles
                .iter()
                .map(|handle| DevicePlane::new(handle, geometry.width, geometry.height))
                .collect();
            engine.emit_into(&out_planes).expect("cubecl emit");
            let read: Vec<Vec<f32>> = out_handles
                .into_iter()
                .map(|handle| read_cubecl(client, handle))
                .collect();
            outputs.push(read);
        }
    }

    let tail = engine.finish().expect("cubecl finish");
    for _ in 0..tail {
        let out_handles: Vec<_> = (0..plane_count).map(|_| client.empty(plane_bytes)).collect();
        let out_planes: Vec<DevicePlane<'_>> = out_handles
            .iter()
            .map(|handle| DevicePlane::new(handle, geometry.width, geometry.height))
            .collect();
        engine.emit_into(&out_planes).expect("cubecl tail emit");
        let read: Vec<Vec<f32>> = out_handles
            .into_iter()
            .map(|handle| read_cubecl(client, handle))
            .collect();
        outputs.push(read);
    }

    let grain = engine.drain_grain_chunks().expect("cubecl drain grain");
    StreamOutputs {
        frames: outputs,
        grain,
    }
}

fn run_gpu_nl4d(
    client: &GpuClient,
    options: Nl4dOptions,
    geometry: PassGeometry,
    profile: PipelineProfile,
    context_frames: &[Vec<Vec<f32>>],
    frames: &[Vec<Vec<f32>>],
    motion: Option<GpuSharedMotion>,
) -> StreamOutputs {
    let kernels = GpuEngineKernels {
        profile,
        ..GpuEngineKernels::default()
    };
    let mut engine =
        GpuNl4d::with_kernels(client, options, geometry, kernels, motion, false).expect("build gpu nl4d");
    let mut outputs = Vec::new();

    for frame in context_frames {
        let planes = upload_gpu_planes(client, frame);
        engine.push_context(&planes).expect("gpu push_context");
    }

    for frame in frames {
        let planes = upload_gpu_planes(client, frame);
        let ready = engine.push(&planes).expect("gpu push");
        for _ in 0..ready {
            let out_planes = alloc_gpu_outputs(client, geometry);
            engine.emit_into(&out_planes).expect("gpu emit");
            let read: Vec<Vec<f32>> = out_planes
                .iter()
                .map(|buf| client.read(buf).expect("read gpu plane"))
                .collect();
            outputs.push(read);
        }
    }

    let tail = engine.finish().expect("gpu finish");
    for _ in 0..tail {
        let out_planes = alloc_gpu_outputs(client, geometry);
        engine.emit_into(&out_planes).expect("gpu tail emit");
        let read: Vec<Vec<f32>> = out_planes
            .iter()
            .map(|buf| client.read(buf).expect("read gpu plane"))
            .collect();
        outputs.push(read);
    }

    let grain = engine.drain_grain_chunks().expect("gpu drain grain");
    StreamOutputs {
        frames: outputs,
        grain,
    }
}

fn assert_stream_parity(label: &str, expected: &[Vec<Vec<f32>>], actual: &[Vec<Vec<f32>>]) {
    assert_eq!(
        expected.len(),
        actual.len(),
        "{label}: emitted frame count mismatch"
    );

    let mut worst_abs = 0.0_f32;
    let mut worst_psnr = f64::INFINITY;
    for (frame_idx, (exp_frame, act_frame)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(
            exp_frame.len(),
            act_frame.len(),
            "{label} frame {frame_idx}: channel count mismatch"
        );
        for (ch, (exp_plane, act_plane)) in exp_frame.iter().zip(act_frame).enumerate() {
            let diff = diff_plane(exp_plane, act_plane);
            worst_abs = worst_abs.max(diff.max_abs);
            worst_psnr = worst_psnr.min(diff.psnr);
            assert!(
                diff.psnr >= PARITY_MIN_PSNR_DB && diff.max_abs <= PARITY_MAX_ABS,
                "{label} frame {frame_idx} ch {ch}: max_abs={} psnr={:.2} dB",
                diff.max_abs,
                diff.psnr,
            );
        }
    }
    eprintln!("{label}: parity OK (min PSNR = {worst_psnr:.2} dB, max_abs = {worst_abs:.3e})");
}

fn assert_grain_chunks_parity(label: &str, expected: &[GrainChunk], actual: &[GrainChunk]) {
    assert_eq!(
        expected.len(),
        actual.len(),
        "{label}: grain chunk count mismatch"
    );
    for (idx, (exp, act)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(exp.frames, act.frames, "{label} chunk {idx}: frame count");
        assert_eq!(
            exp.frame_tables.len(),
            act.frame_tables.len(),
            "{label} chunk {idx}: frame_tables length"
        );
        assert_eq!(
            exp.frame_records.len(),
            act.frame_records.len(),
            "{label} chunk {idx}: frame_records length"
        );
        assert_eq!(
            exp.frame_noise.len(),
            act.frame_noise.len(),
            "{label} chunk {idx}: frame_noise length"
        );
        assert_eq!(
            exp.frame_colour.len(),
            act.frame_colour.len(),
            "{label} chunk {idx}: frame_colour length"
        );

        let mut max_noise_diff = 0.0_f32;
        for (&a, &b) in exp.frame_noise.iter().zip(&act.frame_noise) {
            if a.is_nan() && b.is_nan() {
                continue;
            }
            max_noise_diff = max_noise_diff.max((a - b).abs());
        }
        assert!(
            max_noise_diff <= 1.0e-3,
            "{label} chunk {idx}: frame_noise max_abs = {max_noise_diff}"
        );

        let mut max_record_diff = 0.0_f64;
        for (&a, &b) in exp.frame_records.iter().zip(&act.frame_records) {
            let scale = a.abs().max(1.0);
            max_record_diff = max_record_diff.max((a - b).abs() / scale);
        }
        assert!(
            max_record_diff <= 5.0e-2,
            "{label} chunk {idx}: frame_records max_rel = {max_record_diff}"
        );
    }
}

fn luma_geometry(width: u32, height: u32) -> PassGeometry {
    PassGeometry {
        width,
        height,
        channels: ChannelMode::Luma,
        input: SampleFormat::F32,
        output: SampleFormat::F32,
        full_range: true,
    }
}

fn chroma_geometry(width: u32, height: u32) -> PassGeometry {
    PassGeometry {
        width,
        height,
        channels: ChannelMode::Chroma,
        input: SampleFormat::F32,
        output: SampleFormat::F32,
        full_range: true,
    }
}

fn base_options(temporal_radius: u32) -> Nl4dOptions {
    Nl4dOptions {
        temporal_radius,
        spatial_radius: 4,
        sigma: Some(0.04),
        ..Nl4dOptions::default()
    }
}

#[test]
fn nl4d_profiles_parity() {
    let cube = cubecl_client();
    let gpu = test_gpu_client();
    let geometry = luma_geometry(64, 48);
    let options = base_options(1);
    let frames = synthetic_stream(64, 48, ChannelMode::Luma, 6, 0.04);

    for profile in [
        PipelineProfile::Baseline,
        PipelineProfile::SplitSearch,
        PipelineProfile::F32Search,
    ] {
        let label = format!("nl4d_profile_{profile:?}");
        let expected = run_cubecl_nl4d(&cube, options, geometry, profile, &[], &frames, None);
        let actual = run_gpu_nl4d(&gpu, options, geometry, profile, &[], &frames, None);
        assert_stream_parity(&label, &expected.frames, &actual.frames);
    }
}

#[test]
fn nl4d_pooled_threshold_parity() {
    let cube = cubecl_client();
    let gpu = test_gpu_client();
    let geometry = luma_geometry(64, 48);
    let frames = synthetic_stream(64, 48, ChannelMode::Luma, 6, 0.04);

    for pooled in [true, false] {
        let mut options = base_options(1);
        options.pooled_threshold = pooled;
        let label = format!("nl4d_pooled_{pooled}");
        let expected = run_cubecl_nl4d(
            &cube,
            options,
            geometry,
            PipelineProfile::Baseline,
            &[],
            &frames,
            None,
        );
        let actual = run_gpu_nl4d(
            &gpu,
            options,
            geometry,
            PipelineProfile::Baseline,
            &[],
            &frames,
            None,
        );
        assert_stream_parity(&label, &expected.frames, &actual.frames);
    }
}

#[test]
fn nl4d_grain_data_parity() {
    let cube = cubecl_client();
    let gpu = test_gpu_client();
    let geometry = luma_geometry(64, 48);
    let options = Nl4dOptions {
        temporal_radius: 1,
        spatial_radius: 4,
        sigma: None,
        grain_data: true,
        ..Nl4dOptions::default()
    };
    let frames = synthetic_stream(64, 48, ChannelMode::Luma, 8, 0.04);

    let expected = run_cubecl_nl4d(
        &cube,
        options,
        geometry,
        PipelineProfile::Baseline,
        &[],
        &frames,
        None,
    );
    let actual = run_gpu_nl4d(
        &gpu,
        options,
        geometry,
        PipelineProfile::Baseline,
        &[],
        &frames,
        None,
    );

    assert_stream_parity("nl4d_grain_data", &expected.frames, &actual.frames);
    assert!(!actual.grain.is_empty(), "grain export should emit chunks");
    assert_grain_chunks_parity("nl4d_grain_data", &expected.grain, &actual.grain);
}

#[test]
fn nl4d_luma_chroma_shared_motion_parity() {
    let cube = cubecl_client();
    let gpu = test_gpu_client();
    let luma_width = 64u32;
    let luma_height = 48u32;
    let chroma_width = 32u32;
    let chroma_height = 24u32;
    let luma_geom = luma_geometry(luma_width, luma_height);
    let chroma_geom = chroma_geometry(chroma_width, chroma_height);
    let options = base_options(1);
    let temporal_radius = options.temporal_radius;
    let luma_frames = synthetic_stream(luma_width, luma_height, ChannelMode::Luma, 6, 0.04);
    let chroma_frames = synthetic_stream(chroma_width, chroma_height, ChannelMode::Chroma, 6, 0.03);

    let subsampling = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };
    let reading_slots = lookahead_frames(temporal_radius);
    let model_depth = 2 * temporal_radius + reading_slots + 2;

    let align_cube = crate::engine::align::StorageAlign::from_client(&cube);
    let cube_chroma_grid = fine_motion_ctx(chroma_width, chroma_height, 0, align_cube);
    let cube_luma_ring = LumaMotionRing::new(
        &cube,
        &cube_chroma_grid,
        temporal_radius,
        subsampling,
        reading_slots,
    );
    let cube_models = ModelRing::new(&cube, model_depth);
    let cube_luma_motion = SharedMotion {
        ring: cube_models.clone(),
        luma_motion: Some(RingRole::Writer(cube_luma_ring.clone())),
    };
    let cube_chroma_motion = SharedMotion {
        ring: cube_models,
        luma_motion: Some(RingRole::Reader(cube_luma_ring)),
    };

    let align_gpu = crate::engine::align::StorageAlign::from_gpu_client(&gpu);
    let gpu_chroma_grid = fine_motion_ctx(chroma_width, chroma_height, 0, align_gpu);
    let gpu_luma_ring = GpuLumaMotionRing::new(
        &gpu,
        &gpu_chroma_grid,
        temporal_radius,
        subsampling,
        reading_slots,
    )
    .expect("alloc gpu luma motion ring");
    let gpu_models = GpuModelRing::new(&gpu, model_depth).expect("alloc gpu model ring");
    let (gpu_luma_motion, gpu_chroma_motion) = GpuSharedMotion::pair(gpu_models, Some(gpu_luma_ring));

    let cube_kernels = EngineKernels::default();
    let mut cube_y = Nl4d::with_kernels(
        &cube,
        options,
        luma_geom,
        cube_kernels.clone(),
        Some(cube_luma_motion),
        false,
    )
    .expect("cubecl y");
    let mut cube_uv = Nl4d::with_kernels(
        &cube,
        options,
        chroma_geom,
        cube_kernels,
        Some(cube_chroma_motion),
        false,
    )
    .expect("cubecl uv");

    let gpu_kernels = GpuEngineKernels::default();
    let mut gpu_y = GpuNl4d::with_kernels(
        &gpu,
        options,
        luma_geom,
        gpu_kernels.clone(),
        Some(gpu_luma_motion),
        false,
    )
    .expect("gpu y");
    let mut gpu_uv = GpuNl4d::with_kernels(
        &gpu,
        options,
        chroma_geom,
        gpu_kernels,
        Some(gpu_chroma_motion),
        false,
    )
    .expect("gpu uv");

    let y_bytes = luma_geom.output.plane_bytes(luma_geom.pixels()) as usize;
    let uv_bytes = chroma_geom.output.plane_bytes(chroma_geom.pixels()) as usize;
    let mut exp_y = Vec::new();
    let mut act_y = Vec::new();
    let mut exp_uv = Vec::new();
    let mut act_uv = Vec::new();

    for (y_frame, uv_frame) in luma_frames.iter().zip(&chroma_frames) {
        let cy_h = upload_cubecl_planes(&cube, y_frame);
        let cy_p = [DevicePlane::new(&cy_h[0], luma_width, luma_height)];
        let cy_ready = cube_y.push(&cy_p).expect("cubecl y push");
        for _ in 0..cy_ready {
            let out = cube.empty(y_bytes);
            let out_p = [DevicePlane::new(&out, luma_width, luma_height)];
            cube_y.emit_into(&out_p).expect("cubecl y emit");
            exp_y.push(vec![read_cubecl(&cube, out)]);
        }

        let cuv_h = upload_cubecl_planes(&cube, uv_frame);
        let cuv_p = [
            DevicePlane::new(&cuv_h[0], chroma_width, chroma_height),
            DevicePlane::new(&cuv_h[1], chroma_width, chroma_height),
        ];
        let cuv_ready = cube_uv.push(&cuv_p).expect("cubecl uv push");
        for _ in 0..cuv_ready {
            let out_u = cube.empty(uv_bytes);
            let out_v = cube.empty(uv_bytes);
            let out_p = [
                DevicePlane::new(&out_u, chroma_width, chroma_height),
                DevicePlane::new(&out_v, chroma_width, chroma_height),
            ];
            cube_uv.emit_into(&out_p).expect("cubecl uv emit");
            exp_uv.push(vec![read_cubecl(&cube, out_u), read_cubecl(&cube, out_v)]);
        }

        let gy_p = upload_gpu_planes(&gpu, y_frame);
        let gy_ready = gpu_y.push(&gy_p).expect("gpu y push");
        for _ in 0..gy_ready {
            let out = alloc_gpu_outputs(&gpu, luma_geom);
            gpu_y.emit_into(&out).expect("gpu y emit");
            let read = gpu.read(&out[0]).expect("read gpu y");
            act_y.push(vec![read]);
        }

        let guv_p = upload_gpu_planes(&gpu, uv_frame);
        let guv_ready = gpu_uv.push(&guv_p).expect("gpu uv push");
        for _ in 0..guv_ready {
            let out = alloc_gpu_outputs(&gpu, chroma_geom);
            gpu_uv.emit_into(&out).expect("gpu uv emit");
            let read_u = gpu.read(&out[0]).expect("read gpu u");
            let read_v = gpu.read(&out[1]).expect("read gpu v");
            act_uv.push(vec![read_u, read_v]);
        }
    }

    let cy_tail = cube_y.finish().expect("cubecl y finish");
    let cuv_tail = cube_uv.finish().expect("cubecl uv finish");
    assert_eq!(cy_tail, cuv_tail);
    for _ in 0..cy_tail {
        let out = cube.empty(y_bytes);
        let out_p = [DevicePlane::new(&out, luma_width, luma_height)];
        cube_y.emit_into(&out_p).expect("cubecl y tail emit");
        exp_y.push(vec![read_cubecl(&cube, out)]);

        let out_u = cube.empty(uv_bytes);
        let out_v = cube.empty(uv_bytes);
        let out_p = [
            DevicePlane::new(&out_u, chroma_width, chroma_height),
            DevicePlane::new(&out_v, chroma_width, chroma_height),
        ];
        cube_uv.emit_into(&out_p).expect("cubecl uv tail emit");
        exp_uv.push(vec![read_cubecl(&cube, out_u), read_cubecl(&cube, out_v)]);
    }

    let gy_tail = gpu_y.finish().expect("gpu y finish");
    let guv_tail = gpu_uv.finish().expect("gpu uv finish");
    assert_eq!(gy_tail, guv_tail);
    for _ in 0..gy_tail {
        let out = alloc_gpu_outputs(&gpu, luma_geom);
        gpu_y.emit_into(&out).expect("gpu y tail emit");
        let read = gpu.read(&out[0]).expect("read gpu y tail");
        act_y.push(vec![read]);

        let out_uv = alloc_gpu_outputs(&gpu, chroma_geom);
        gpu_uv.emit_into(&out_uv).expect("gpu uv tail emit");
        let read_u = gpu.read(&out_uv[0]).expect("read gpu u tail");
        let read_v = gpu.read(&out_uv[1]).expect("read gpu v tail");
        act_uv.push(vec![read_u, read_v]);
    }

    assert_stream_parity("nl4d_shared_luma", &exp_y, &act_y);
    assert_stream_parity("nl4d_shared_chroma", &exp_uv, &act_uv);
}

#[test]
fn nl4d_scene_cut_and_context_flush_parity() {
    let cube = cubecl_client();
    let gpu = test_gpu_client();
    let geometry = luma_geometry(64, 48);
    let options = Nl4dOptions {
        temporal_radius: 1,
        spatial_radius: 4,
        sigma: None,
        ..Nl4dOptions::default()
    };
    let all_frames = synthetic_cut_stream(64, 48, 9, 5, 0.04);
    let context = &all_frames[..2];
    let main = &all_frames[2..];

    let expected = run_cubecl_nl4d(
        &cube,
        options,
        geometry,
        PipelineProfile::Baseline,
        context,
        main,
        None,
    );
    let actual = run_gpu_nl4d(
        &gpu,
        options,
        geometry,
        PipelineProfile::Baseline,
        context,
        main,
        None,
    );

    assert_stream_parity("nl4d_scene_cut_context", &expected.frames, &actual.frames);
}

#[test]
fn nl4d_reset_second_stream_parity() {
    let cube = cubecl_client();
    let gpu = test_gpu_client();
    let geometry = luma_geometry(64, 48);
    let options = base_options(1);
    let first = synthetic_stream(64, 48, ChannelMode::Luma, 4, 0.04);
    let second = synthetic_stream(64, 48, ChannelMode::Luma, 5, 0.03);

    let mut gpu_engine = GpuNl4d::new(&gpu, options, geometry).expect("build gpu nl4d");
    for frame in &first {
        let planes = upload_gpu_planes(&gpu, frame);
        let ready = gpu_engine.push(&planes).expect("first push");
        for _ in 0..ready {
            let out = alloc_gpu_outputs(&gpu, geometry);
            gpu_engine.emit_into(&out).expect("first emit");
        }
    }
    gpu_engine.reset();

    let mut second_gpu_outputs = Vec::new();
    for frame in &second {
        let planes = upload_gpu_planes(&gpu, frame);
        let ready = gpu_engine.push(&planes).expect("second push");
        for _ in 0..ready {
            let out = alloc_gpu_outputs(&gpu, geometry);
            gpu_engine.emit_into(&out).expect("second emit");
            let read: Vec<Vec<f32>> = out
                .iter()
                .map(|buf| gpu.read(buf).expect("read second output"))
                .collect();
            second_gpu_outputs.push(read);
        }
    }
    let tail = gpu_engine.finish().expect("second finish");
    for _ in 0..tail {
        let out = alloc_gpu_outputs(&gpu, geometry);
        gpu_engine.emit_into(&out).expect("second tail emit");
        let read: Vec<Vec<f32>> = out
            .iter()
            .map(|buf| gpu.read(buf).expect("read second tail output"))
            .collect();
        second_gpu_outputs.push(read);
    }

    let fresh_gpu = run_gpu_nl4d(
        &gpu,
        options,
        geometry,
        PipelineProfile::Baseline,
        &[],
        &second,
        None,
    );
    assert_eq!(
        fresh_gpu.frames, second_gpu_outputs,
        "reset must match a fresh GpuNl4d bit-for-bit"
    );

    let expected = run_cubecl_nl4d(
        &cube,
        options,
        geometry,
        PipelineProfile::Baseline,
        &[],
        &second,
        None,
    );
    assert_stream_parity("nl4d_reset_second_stream", &expected.frames, &second_gpu_outputs);
}

#[test]
fn rust_gpu_only_disable_f16_falls_back_to_f32() {
    let options_open = OpenOptions {
        disable_f16: true,
        ..OpenOptions::default()
    };
    let client = GpuClient::open_with(Device::Discrete { index: 0 }, options_open)
        .expect("open rust-gpu client with disable_f16");
    let geometry = luma_geometry(64, 48);
    let options = base_options(1);
    let frames = synthetic_stream(64, 48, ChannelMode::Luma, 5, 0.04);

    for profile in [PipelineProfile::Baseline, PipelineProfile::SplitSearch] {
        let kernels = GpuEngineKernels {
            profile,
            ..GpuEngineKernels::default()
        };
        let engine = GpuNl4d::with_kernels(&client, options, geometry, kernels, None, false)
            .expect("build gpu nl4d without f16");
        assert!(
            !engine.inner_for_test().uses_f16_search(),
            "disable_f16 must select f32 search for {profile:?}"
        );
        drop(engine);

        let result = run_gpu_nl4d(&client, options, geometry, profile, &[], &frames, None);
        assert_eq!(result.frames.len(), frames.len());
    }
}

#[test]
fn rust_gpu_only_profiles_grain_and_guides() {
    let client = test_gpu_client();
    let geometry = luma_geometry(64, 48);
    let frames = synthetic_stream(64, 48, ChannelMode::Luma, 6, 0.04);

    let grain_options = Nl4dOptions {
        temporal_radius: 1,
        spatial_radius: 4,
        sigma: None,
        grain_data: true,
        ..Nl4dOptions::default()
    };
    let result = run_gpu_nl4d(
        &client,
        grain_options,
        geometry,
        PipelineProfile::Baseline,
        &[],
        &frames,
        None,
    );
    assert_eq!(result.frames.len(), frames.len());
    assert!(!result.grain.is_empty());

    let split_result = run_gpu_nl4d(
        &client,
        base_options(1),
        geometry,
        PipelineProfile::SplitSearch,
        &[],
        &frames,
        None,
    );
    assert_eq!(split_result.frames.len(), frames.len());

    let mut guides = GpuNl4d::with_kernels(
        &client,
        base_options(1),
        geometry,
        GpuEngineKernels::default(),
        None,
        true,
    )
    .expect("build guides-only gpu nl4d");
    guides.sample_device_time(1);
    let mut emitted = 0;
    for frame in &frames {
        let planes = upload_gpu_planes(&client, frame);
        let ready = guides.push(&planes).expect("guides push");
        for _ in 0..ready {
            let out = alloc_gpu_outputs(&client, geometry);
            guides.emit_into(&out).expect("guides emit");
            emitted += 1;
        }
    }
    let tail = guides.finish().expect("guides finish");
    for _ in 0..tail {
        let out = alloc_gpu_outputs(&client, geometry);
        guides.emit_into(&out).expect("guides tail emit");
        emitted += 1;
    }
    assert_eq!(emitted, frames.len());
}
