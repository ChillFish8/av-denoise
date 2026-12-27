use crate::engine::{PassGeometry, SampleFormat};
use crate::gpu::{Device, GpuBuffer, GpuClient, OpenOptions};
use crate::grain::GrainChunk;
use crate::motion::shared::SharedMotion;
use crate::nl4d::Nl4dOptions;
use crate::nl4d::engine::Nl4d;
use crate::options::ChannelMode;
use crate::testing::test_gpu_client;
use crate::tune::{EngineKernels, PipelineProfile};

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

fn run_gpu_nl4d(
    client: &GpuClient,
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
    let mut engine = Nl4d::with_kernels(client, options, geometry, kernels, motion, false, false, false)
        .expect("build gpu nl4d");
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

fn base_options(temporal_radius: u32) -> Nl4dOptions {
    Nl4dOptions {
        temporal_radius,
        spatial_radius: 4,
        sigma: Some(0.04),
        ..Nl4dOptions::default()
    }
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
        let kernels = EngineKernels {
            profile,
            ..EngineKernels::default()
        };
        let engine = Nl4d::with_kernels(&client, options, geometry, kernels, None, false, false, false)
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

    let mut guides = Nl4d::with_kernels(
        &client,
        base_options(1),
        geometry,
        EngineKernels::default(),
        None,
        true,
        false,
        false,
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
