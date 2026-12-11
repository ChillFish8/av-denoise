use crate::engine::{PassGeometry, SampleFormat};
use crate::error::Error;
use crate::gpu::{GpuBuffer, GpuClient, WORD_BYTES};
use crate::motion::gpu::shared::GpuSharedMotion;
use crate::nlmeans::gpu::denoiser::{GpuNlmDenoiser, GpuRingView};
use crate::nlmeans::gpu::engine::GpuNlmeans;
use crate::nlmeans::{
    ChannelMode,
    DenoisingMode,
    HqParams,
    NlmParams,
    NlmTuning,
    NlmeansAlgorithm,
    NlmeansOptions,
    PrefilterMode,
};
use crate::testing::test_gpu_client;
use crate::tune::sites::{NLM_WINDOW, SEPARABLE_MAX_ABS, SEPARABLE_MIN_PSNR, WindowCandidate};
use crate::tune::{GpuKernelSelector, SiteCandidate, diff_plane};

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
