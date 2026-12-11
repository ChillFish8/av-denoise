use cubecl::prelude::*;

use crate::engine::{DevicePlane, PassEngine, PassGeometry, SampleFormat};
use crate::error::Error;
use crate::gpu::parity::{cubecl_client, read_cubecl};
use crate::gpu::{GpuBuffer, GpuClient, WORD_BYTES};
use crate::motion::gpu::luma_ring::GpuLumaMotionRing;
use crate::motion::gpu::shared::{GpuModelRing, GpuSharedMotion};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::{LumaMotionRing, ModelRing, RingRole, SharedMotion, Subsampling};
use crate::nlmeans::denoiser::lookahead_frames;
use crate::nlmeans::gpu::denoiser::{GpuNlmDenoiser, GpuRingView};
use crate::nlmeans::gpu::engine::GpuNlmeans;
use crate::nlmeans::{
    ChannelMode,
    DEFAULT_PILOT_STRENGTH_SCALE,
    DenoisingMode,
    HqParams,
    NlmParams,
    NlmTuning,
    Nlmeans,
    NlmeansAlgorithm,
    NlmeansHqOptions,
    NlmeansOptions,
    PrefilterMode,
};
use crate::testing::test_gpu_client;
use crate::tune::sites::{NLM_WINDOW, SEPARABLE_MAX_ABS, SEPARABLE_MIN_PSNR, WindowCandidate};
use crate::tune::{GpuKernelSelector, SiteCandidate, diff_plane};

/// Minimum PSNR in dB for full denoiser parity against CubeCL.
const PARITY_MIN_PSNR_DB: f64 = 75.0;

/// Largest per-sample absolute difference allowed for full denoiser parity against CubeCL.
const PARITY_MAX_ABS: f32 = 2.0e-3;

fn fast_algorithm(
    temporal_radius: u32,
    patch_radius: u32,
    search_radius: u32,
    strength: f32,
    prefilter: PrefilterMode,
) -> NlmeansAlgorithm {
    let mode = if temporal_radius == 0 {
        DenoisingMode::Spacial
    } else {
        DenoisingMode::Temporal {
            radius: temporal_radius,
        }
    };

    NlmeansAlgorithm::Fast(NlmeansOptions {
        prefilter,
        tuning: NlmTuning {
            search_radius: Some(search_radius),
            patch_radius: Some(patch_radius),
            strength: Some(strength),
            self_weight: None,
        },
        mode,
    })
}

fn hq_algorithm(
    temporal_radius: u32,
    patch_radius: u32,
    search_radius: u32,
    prefilter: PrefilterMode,
    sigma: Option<f32>,
) -> NlmeansAlgorithm {
    let mode = if temporal_radius == 0 {
        DenoisingMode::Spacial
    } else {
        DenoisingMode::Temporal {
            radius: temporal_radius,
        }
    };
    let hq = match sigma {
        Some(value) => HqParams::with_sigma(value),
        None => HqParams::default(),
    };

    NlmeansAlgorithm::Hq(NlmeansHqOptions {
        nlm: NlmeansOptions {
            prefilter,
            tuning: NlmTuning {
                search_radius: Some(search_radius),
                patch_radius: Some(patch_radius),
                strength: Some(1.0),
                self_weight: None,
            },
            mode,
        },
        hq,
    })
}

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

fn run_cubecl_engine(
    client: &Client,
    algorithm: NlmeansAlgorithm,
    geometry: PassGeometry,
    context_frames: &[Vec<Vec<f32>>],
    frames: &[Vec<Vec<f32>>],
    motion: Option<SharedMotion>,
) -> Vec<Vec<Vec<f32>>> {
    let kernels = crate::tune::EngineKernels::default();
    let mut engine = Nlmeans::with_kernels(client, algorithm, geometry, kernels, motion, false)
        .expect("build cubecl nlmeans");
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
        engine.emit_into(&out_planes).expect("cubecl flush emit");
        let read: Vec<Vec<f32>> = out_handles
            .into_iter()
            .map(|handle| read_cubecl(client, handle))
            .collect();
        outputs.push(read);
    }

    outputs
}

fn run_gpu_engine(
    client: &GpuClient,
    algorithm: NlmeansAlgorithm,
    geometry: PassGeometry,
    context_frames: &[Vec<Vec<f32>>],
    frames: &[Vec<Vec<f32>>],
    motion: Option<GpuSharedMotion>,
    selector: Option<GpuKernelSelector>,
) -> Vec<Vec<Vec<f32>>> {
    let kernels = crate::tune::GpuEngineKernels::default();
    let mut engine = GpuNlmeans::with_kernels(client, algorithm, geometry, kernels, motion, false)
        .expect("build gpu nlmeans");
    if let Some(selector) = selector {
        engine.set_selector(selector);
    }

    let mut outputs = Vec::new();

    for frame in context_frames {
        let planes = upload_gpu_planes(client, frame);
        engine.context(&planes).expect("gpu context");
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

    let tail = engine.flush().expect("gpu flush");
    for _ in 0..tail {
        let out_planes = alloc_gpu_outputs(client, geometry);
        engine.emit_into(&out_planes).expect("gpu flush emit");
        let read: Vec<Vec<f32>> = out_planes
            .iter()
            .map(|buf| client.read(buf).expect("read gpu plane"))
            .collect();
        outputs.push(read);
    }

    outputs
}

fn assert_stream_parity(label: &str, expected: &[Vec<Vec<f32>>], actual: &[Vec<Vec<f32>>]) {
    assert_eq!(
        expected.len(),
        actual.len(),
        "{label}: emitted frame count mismatch"
    );

    for (frame_idx, (exp_frame, act_frame)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(
            exp_frame.len(),
            act_frame.len(),
            "{label} frame {frame_idx}: channel count"
        );

        for (ch, (exp, act)) in exp_frame.iter().zip(act_frame).enumerate() {
            let diff = diff_plane(exp, act);
            assert!(
                diff.psnr >= PARITY_MIN_PSNR_DB && diff.max_abs <= PARITY_MAX_ABS,
                "{label} frame {frame_idx} ch {ch}: psnr={:.2} dB (min {PARITY_MIN_PSNR_DB}), \
                 max_abs={:.6} (max {PARITY_MAX_ABS})",
                diff.psnr,
                diff.max_abs,
            );
        }
    }
}

fn geometry_f32(width: u32, height: u32, channels: ChannelMode) -> PassGeometry {
    PassGeometry {
        width,
        height,
        channels,
        input: SampleFormat::F32,
        output: SampleFormat::F32,
        full_range: false,
    }
}

#[test]
fn parity_spatial_only_odd_dims_luma_and_chroma() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let algorithm = fast_algorithm(0, 2, 3, 4.0, PrefilterMode::None);

    for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
        let geometry = geometry_f32(73, 51, channels);
        let frames = synthetic_stream(73, 51, channels, 3, 0.04);

        let expected = run_cubecl_engine(&cubecl, algorithm, geometry, &[], &frames, None);
        let actual = run_gpu_engine(&gpu, algorithm, geometry, &[], &frames, None, None);

        assert_stream_parity(&format!("spatial_{channels:?}"), &expected, &actual);
    }
}

#[test]
fn parity_temporal_tr1_and_tr2() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();

    for temporal_radius in [1u32, 2] {
        let algorithm = fast_algorithm(temporal_radius, 2, 2, 5.0, PrefilterMode::None);
        let geometry = geometry_f32(67, 49, ChannelMode::Luma);
        let frames = synthetic_stream(67, 49, ChannelMode::Luma, 6, 0.04);

        let expected = run_cubecl_engine(&cubecl, algorithm, geometry, &[], &frames, None);
        let actual = run_gpu_engine(&gpu, algorithm, geometry, &[], &frames, None, None);

        assert_stream_parity(&format!("temporal_tr{temporal_radius}"), &expected, &actual);
    }
}

#[test]
fn parity_hq_pilot_tr1_and_tr2() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let pilot = PrefilterMode::NlmSpatial {
        strength_scale: DEFAULT_PILOT_STRENGTH_SCALE,
    };

    for temporal_radius in [1u32, 2] {
        let algorithm = hq_algorithm(temporal_radius, 2, 2, pilot, Some(8.0 / 255.0));
        let geometry = geometry_f32(64, 48, ChannelMode::Luma);
        let frames = synthetic_stream(64, 48, ChannelMode::Luma, 6, 0.035);

        let expected = run_cubecl_engine(&cubecl, algorithm, geometry, &[], &frames, None);
        let actual = run_gpu_engine(&gpu, algorithm, geometry, &[], &frames, None, None);

        assert_stream_parity(&format!("hq_pilot_tr{temporal_radius}"), &expected, &actual);
    }
}

#[test]
fn parity_bilateral_prefilter_and_separable_path() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let geometry = geometry_f32(64, 48, ChannelMode::Luma);
    let frames = synthetic_stream(64, 48, ChannelMode::Luma, 5, 0.04);

    let bilateral = fast_algorithm(
        1,
        2,
        2,
        5.0,
        PrefilterMode::Bilateral {
            sigma_s: 2.0,
            sigma_r: 0.08,
        },
    );
    let expected = run_cubecl_engine(&cubecl, bilateral, geometry, &[], &frames, None);
    let actual = run_gpu_engine(&gpu, bilateral, geometry, &[], &frames, None, None);
    assert_stream_parity("bilateral", &expected, &actual);

    let separable = fast_algorithm(1, 9, 2, 5.0, PrefilterMode::None);
    let expected = run_cubecl_engine(&cubecl, separable, geometry, &[], &frames, None);
    let actual = run_gpu_engine(&gpu, separable, geometry, &[], &frames, None, None);
    assert_stream_parity("separable", &expected, &actual);
}

#[test]
fn parity_hq_scene_cut_and_auto_noise() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let pilot = PrefilterMode::NlmSpatial {
        strength_scale: DEFAULT_PILOT_STRENGTH_SCALE,
    };
    let algorithm = hq_algorithm(1, 2, 2, pilot, None);
    let geometry = geometry_f32(96, 64, ChannelMode::Luma);

    let mut frames = Vec::new();
    for frame in 0..8u32 {
        let base = if frame < 4 { 0.25 } else { 0.72 };
        let seed = if frame < 4 { 0x1111 } else { 0x7777 };
        let plane = synthetic_plane(96, 64, frame, base, 0.03, seed);
        frames.push(vec![plane]);
    }

    let expected = run_cubecl_engine(&cubecl, algorithm, geometry, &[], &frames, None);
    let actual = run_gpu_engine(&gpu, algorithm, geometry, &[], &frames, None, None);
    assert_stream_parity("hq_scene_cut", &expected, &actual);
}

#[test]
fn parity_luma_chroma_shared_motion() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();

    let temporal_radius = 1u32;
    let luma_width = 96u32;
    let luma_height = 64u32;
    let chroma_width = luma_width / 2;
    let chroma_height = luma_height / 2;
    let subsampling = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };
    let reading_slots = lookahead_frames(temporal_radius);
    let model_depth = 2 * temporal_radius + reading_slots + 2;

    let pilot = PrefilterMode::NlmSpatial {
        strength_scale: DEFAULT_PILOT_STRENGTH_SCALE,
    };
    let algorithm = hq_algorithm(temporal_radius, 2, 2, pilot, Some(8.0 / 255.0));

    let luma_geom = geometry_f32(luma_width, luma_height, ChannelMode::Luma);
    let chroma_geom = geometry_f32(chroma_width, chroma_height, ChannelMode::Chroma);
    let luma_frames = synthetic_stream(luma_width, luma_height, ChannelMode::Luma, 6, 0.035);
    let chroma_frames = synthetic_stream(chroma_width, chroma_height, ChannelMode::Chroma, 6, 0.025);

    let cubecl_align = crate::engine::align::StorageAlign::from_client(&cubecl);
    let cubecl_chroma_grid = fine_motion_ctx(chroma_width, chroma_height, 0, cubecl_align);
    let cubecl_luma_ring = LumaMotionRing::new(
        &cubecl,
        &cubecl_chroma_grid,
        temporal_radius,
        subsampling,
        reading_slots,
    );
    let cubecl_models = ModelRing::new(&cubecl, model_depth);
    let cubecl_luma_motion = SharedMotion {
        ring: cubecl_models.clone(),
        luma_motion: Some(RingRole::Writer(cubecl_luma_ring.clone())),
    };
    let cubecl_chroma_motion = SharedMotion {
        ring: cubecl_models,
        luma_motion: Some(RingRole::Reader(cubecl_luma_ring)),
    };

    let gpu_align = crate::engine::align::StorageAlign::from_gpu_client(&gpu);
    let gpu_chroma_grid = fine_motion_ctx(chroma_width, chroma_height, 0, gpu_align);
    let gpu_luma_ring = GpuLumaMotionRing::new(
        &gpu,
        &gpu_chroma_grid,
        temporal_radius,
        subsampling,
        reading_slots,
    )
    .expect("gpu luma motion ring");
    let gpu_models = GpuModelRing::new(&gpu, model_depth).expect("gpu model ring");
    let (gpu_luma_motion, gpu_chroma_motion) = GpuSharedMotion::pair(gpu_models, Some(gpu_luma_ring));

    let cubecl_kernels = crate::tune::EngineKernels::default();
    let mut cubecl_y = Nlmeans::with_kernels(
        &cubecl,
        algorithm,
        luma_geom,
        cubecl_kernels.clone(),
        Some(cubecl_luma_motion),
        false,
    )
    .expect("cubecl y");
    let mut cubecl_uv = Nlmeans::with_kernels(
        &cubecl,
        algorithm,
        chroma_geom,
        cubecl_kernels,
        Some(cubecl_chroma_motion),
        false,
    )
    .expect("cubecl uv");

    let gpu_kernels = crate::tune::GpuEngineKernels::default();
    let mut gpu_y = GpuNlmeans::with_kernels(
        &gpu,
        algorithm,
        luma_geom,
        gpu_kernels.clone(),
        Some(gpu_luma_motion),
        false,
    )
    .expect("gpu y");
    let mut gpu_uv = GpuNlmeans::with_kernels(
        &gpu,
        algorithm,
        chroma_geom,
        gpu_kernels,
        Some(gpu_chroma_motion),
        false,
    )
    .expect("gpu uv");

    let y_bytes = luma_geom.output.plane_bytes(luma_geom.pixels()) as usize;
    let uv_bytes = chroma_geom.output.plane_bytes(chroma_geom.pixels()) as usize;
    let mut exp_uv = Vec::new();
    let mut act_uv = Vec::new();

    for (y_frame, uv_frame) in luma_frames.iter().zip(&chroma_frames) {
        let cy_h = upload_cubecl_planes(&cubecl, y_frame);
        let cy_p = [DevicePlane::new(&cy_h[0], luma_width, luma_height)];
        let cy_ready = cubecl_y.push(&cy_p).expect("cubecl y push");
        if cy_ready > 0 {
            let out = cubecl.empty(y_bytes);
            let out_p = [DevicePlane::new(&out, luma_width, luma_height)];
            cubecl_y.emit_into(&out_p).expect("cubecl y emit");
        }

        let cuv_h = upload_cubecl_planes(&cubecl, uv_frame);
        let cuv_p = [
            DevicePlane::new(&cuv_h[0], chroma_width, chroma_height),
            DevicePlane::new(&cuv_h[1], chroma_width, chroma_height),
        ];
        let cuv_ready = cubecl_uv.push(&cuv_p).expect("cubecl uv push");
        if cuv_ready > 0 {
            let out_u = cubecl.empty(uv_bytes);
            let out_v = cubecl.empty(uv_bytes);
            let out_p = [
                DevicePlane::new(&out_u, chroma_width, chroma_height),
                DevicePlane::new(&out_v, chroma_width, chroma_height),
            ];
            cubecl_uv.emit_into(&out_p).expect("cubecl uv emit");
            exp_uv.push(vec![read_cubecl(&cubecl, out_u), read_cubecl(&cubecl, out_v)]);
        }

        let gy_p = upload_gpu_planes(&gpu, y_frame);
        let gy_ready = gpu_y.push(&gy_p).expect("gpu y push");
        if gy_ready > 0 {
            let out = alloc_gpu_outputs(&gpu, luma_geom);
            gpu_y.emit_into(&out).expect("gpu y emit");
        }

        let guv_p = upload_gpu_planes(&gpu, uv_frame);
        let guv_ready = gpu_uv.push(&guv_p).expect("gpu uv push");
        if guv_ready > 0 {
            let out = alloc_gpu_outputs(&gpu, chroma_geom);
            gpu_uv.emit_into(&out).expect("gpu uv emit");
            act_uv.push(vec![
                gpu.read(&out[0]).expect("read gpu u"),
                gpu.read(&out[1]).expect("read gpu v"),
            ]);
        }
    }

    let cy_tail = cubecl_y.finish().expect("cubecl y finish");
    let cuv_tail = cubecl_uv.finish().expect("cubecl uv finish");
    let gy_tail = gpu_y.flush().expect("gpu y flush");
    let guv_tail = gpu_uv.flush().expect("gpu uv flush");
    assert_eq!(cy_tail, gy_tail);
    assert_eq!(cuv_tail, guv_tail);

    for _ in 0..cy_tail {
        let out = cubecl.empty(y_bytes);
        cubecl_y
            .emit_into(&[DevicePlane::new(&out, luma_width, luma_height)])
            .expect("cubecl y tail");
        let out_u = cubecl.empty(uv_bytes);
        let out_v = cubecl.empty(uv_bytes);
        cubecl_uv
            .emit_into(&[
                DevicePlane::new(&out_u, chroma_width, chroma_height),
                DevicePlane::new(&out_v, chroma_width, chroma_height),
            ])
            .expect("cubecl uv tail");
        exp_uv.push(vec![read_cubecl(&cubecl, out_u), read_cubecl(&cubecl, out_v)]);

        let gy_out = alloc_gpu_outputs(&gpu, luma_geom);
        gpu_y.emit_into(&gy_out).expect("gpu y tail");
        let guv_out = alloc_gpu_outputs(&gpu, chroma_geom);
        gpu_uv.emit_into(&guv_out).expect("gpu uv tail");
        act_uv.push(vec![
            gpu.read(&guv_out[0]).expect("read gpu u tail"),
            gpu.read(&guv_out[1]).expect("read gpu v tail"),
        ]);
    }

    assert_stream_parity("shared_motion_chroma", &exp_uv, &act_uv);
}

#[test]
fn parity_context_frames_and_flush() {
    let cubecl = cubecl_client();
    let gpu = test_gpu_client();
    let algorithm = fast_algorithm(1, 2, 2, 5.0, PrefilterMode::None);
    let geometry = geometry_f32(64, 48, ChannelMode::Luma);
    let all_frames = synthetic_stream(64, 48, ChannelMode::Luma, 6, 0.04);
    let context = &all_frames[..1];
    let main = &all_frames[1..];

    let expected = run_cubecl_engine(&cubecl, algorithm, geometry, context, main, None);
    let actual = run_gpu_engine(&gpu, algorithm, geometry, context, main, None, None);

    assert_stream_parity("context_and_flush", &expected, &actual);
}

#[test]
fn rust_gpu_forced_window_shapes_match_baseline() {
    let gpu = test_gpu_client();
    let algorithm = fast_algorithm(1, 2, 2, 5.0, PrefilterMode::None);
    let geometry = geometry_f32(67, 45, ChannelMode::Luma);
    let frames = synthetic_stream(67, 45, ChannelMode::Luma, 5, 0.04);

    let baseline = run_gpu_engine(&gpu, algorithm, geometry, &[], &frames, None, None);

    let candidates = [
        WindowCandidate::Block32x16,
        WindowCandidate::Separable32x8,
        WindowCandidate::Separable16x16,
    ];
    for candidate in candidates {
        let selector = GpuKernelSelector::baseline(&gpu).with_override(NLM_WINDOW, candidate.name());
        let forced = run_gpu_engine(&gpu, algorithm, geometry, &[], &frames, None, Some(selector));
        assert_eq!(baseline.len(), forced.len());

        for (frame_idx, (exp_frame, act_frame)) in baseline.iter().zip(&forced).enumerate() {
            let diff = diff_plane(&exp_frame[0], &act_frame[0]);
            if candidate.separable() {
                assert!(
                    diff.psnr >= SEPARABLE_MIN_PSNR && diff.max_abs <= SEPARABLE_MAX_ABS,
                    "{} frame {frame_idx}: psnr={:.2} max_abs={:.6}",
                    candidate.name(),
                    diff.psnr,
                    diff.max_abs,
                );
            } else {
                assert!(
                    diff.psnr >= 100.0 && diff.max_abs <= 1.0e-5,
                    "{} frame {frame_idx}: psnr={:.2} max_abs={:.6}",
                    candidate.name(),
                    diff.psnr,
                    diff.max_abs,
                );
            }
        }
    }
}

#[test]
fn rust_gpu_engine_lifecycle_machinery_and_reset() {
    let gpu = test_gpu_client();
    let geometry = geometry_f32(64, 48, ChannelMode::Luma);
    let algorithm = fast_algorithm(1, 2, 2, 5.0, PrefilterMode::None);
    let frames = synthetic_stream(64, 48, ChannelMode::Luma, 4, 0.04);

    let mut engine = GpuNlmeans::new(&gpu, algorithm, geometry).expect("build gpu nlmeans");
    engine.sample_device_time(1);

    let out_buf = alloc_gpu_outputs(&gpu, geometry);
    let nothing = engine.emit_into(&out_buf);
    assert!(matches!(nothing, Err(Error::NothingToEmit)));

    let p0 = upload_gpu_planes(&gpu, &frames[0]);
    let p1 = upload_gpu_planes(&gpu, &frames[1]);
    assert_eq!(engine.push(&p0).expect("push 0"), 0);
    assert!(matches!(engine.context(&p1), Err(Error::ContextAfterPush)));
    assert_eq!(engine.push(&p1).expect("push 1"), 1);
    assert!(matches!(engine.push(&p1), Err(Error::OutputsPending)));

    engine.emit_into(&out_buf).expect("emit 0");
    let first_run: Vec<f32> = gpu.read(&out_buf[0]).expect("read first run");
    engine.reset();

    assert_eq!(engine.push(&p0).expect("push 0 after reset"), 0);
    assert_eq!(engine.push(&p1).expect("push 1 after reset"), 1);
    engine.emit_into(&out_buf).expect("emit 0 after reset");
    let second_run: Vec<f32> = gpu.read(&out_buf[0]).expect("read second run");
    assert_eq!(first_run, second_run);

    let timing = engine.timings();
    if gpu.has_timestamps() {
        assert!(timing.device_samples > 0);
    }

    let params = NlmParams {
        temporal_radius: 1,
        patch_radius: 2,
        search_radius: 2,
        hq: Some(HqParams::with_sigma(8.0 / 255.0)),
        ..NlmParams::default()
    };
    let mut denoiser = GpuNlmDenoiser::new(&gpu, params, 64, 48).expect("build denoiser");
    denoiser.enable_search_ring().expect("enable search ring");

    let mut got_view = false;
    for frame in &frames {
        let planes = upload_gpu_planes(&gpu, frame);
        denoiser
            .push_planes(&planes, SampleFormat::F32)
            .expect("push denoiser");
        if let Some(view) = denoiser.submit_machinery(1).expect("submit machinery") {
            let ring_view: GpuRingView = view;
            assert!(ring_view.search_input.is_some());
            assert_eq!(ring_view.neighbour_slots.len(), 2);
            assert!(ring_view.mv_field.bytes() >= WORD_BYTES);
            assert!(ring_view.confidence.bytes() >= WORD_BYTES);
            got_view = true;
        }
    }

    assert!(
        got_view,
        "submit_machinery must yield a GpuRingView once window fills"
    );
}
