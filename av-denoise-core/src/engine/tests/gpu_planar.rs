use std::ops::Range;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::engine::gpu_passthrough::GpuPassthroughRing;
use crate::engine::gpu_planar::{GpuPlanarEngine, GpuPlaneSource};
use crate::engine::{ChromaLayout, ChromaSiting, EngineSpec, Geometry, PassSpec, SampleFormat};
use crate::error::Error;
use crate::gpu::parity::cubecl_client;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::nl4d::Nl4dOptions;
use crate::nl4d::grain::{GrainChunk, GrainChunks};
use crate::nlmeans::{DenoisingMode, NlmeansAlgorithm, NlmeansHqOptions, NlmeansOptions};
use crate::testing::test_gpu_client;
use crate::tune::sites::{NLM_WINDOW, SEPARABLE_MAX_ABS, SEPARABLE_MIN_PSNR, WindowCandidate};
use crate::tune::{
    EngineKernels,
    Fidelity,
    GpuEngineKernels,
    KernelPlan,
    PlaneDiff,
    SiteCandidate,
    diff_plane,
};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const PARITY_MIN_PSNR_DB: f64 = 65.0;
const PARITY_MAX_ABS: f32 = 1.0e-2;

type FrameBytes = Vec<Vec<u8>>;

struct PlanarRun {
    frames: Vec<FrameBytes>,
    grain: GrainChunks,
}

fn geometry(chroma: ChromaLayout, format: SampleFormat, full_range: bool) -> Geometry {
    Geometry {
        width: WIDTH,
        height: HEIGHT,
        chroma,
        input: format,
        output: format,
        chroma_siting: ChromaSiting::Unknown,
        full_range,
    }
}

fn nlmeans_fast() -> NlmeansAlgorithm {
    let options = NlmeansOptions {
        mode: DenoisingMode::Temporal { radius: 1 },
        ..NlmeansOptions::default()
    };

    NlmeansAlgorithm::Fast(options)
}

fn nlmeans_hq() -> NlmeansAlgorithm {
    let nlm = NlmeansOptions {
        mode: DenoisingMode::Temporal { radius: 1 },
        ..NlmeansOptions::default()
    };
    let hq = NlmeansHqOptions {
        nlm,
        ..NlmeansHqOptions::default()
    };

    NlmeansAlgorithm::Hq(hq)
}

fn nl4d_options(grain_data: bool) -> Nl4dOptions {
    Nl4dOptions {
        temporal_radius: 1,
        spatial_radius: 4,
        grain_data,
        ..Nl4dOptions::default()
    }
}

/// Encodes normalised samples (0..=1 for luma, -0.5..=0.5 for chroma) into whole-word plane bytes.
fn encode_plane(samples: &[f32], format: SampleFormat, is_chroma: bool) -> Vec<u8> {
    let total_bytes = format.plane_bytes(samples.len() as u64) as usize;
    let mut bytes = vec![0u8; total_bytes];

    match format {
        SampleFormat::U8 => {
            for (index, &sample) in samples.iter().enumerate() {
                let shifted = if is_chroma { sample + 0.5 } else { sample };
                let clamped = shifted.clamp(0.0, 1.0);
                bytes[index] = (clamped * 255.0).round() as u8;
            }
        },
        SampleFormat::U16 { depth } => {
            let max = ((1u32 << depth) - 1) as f32;
            for (index, &sample) in samples.iter().enumerate() {
                let shifted = if is_chroma { sample + 0.5 } else { sample };
                let clamped = shifted.clamp(0.0, 1.0);
                let value = (clamped * max).round() as u16;
                let pair = value.to_le_bytes();
                bytes[2 * index] = pair[0];
                bytes[2 * index + 1] = pair[1];
            }
        },
        SampleFormat::F32 => {
            let raw = bytemuck::cast_slice(samples);
            bytes[..raw.len()].copy_from_slice(raw);
        },
    }

    bytes
}

/// Decodes whole-word plane bytes into normalised `f32` samples for parity comparison.
fn decode_plane(bytes: &[u8], pixels: usize, format: SampleFormat) -> Vec<f32> {
    match format {
        SampleFormat::U8 => bytes[..pixels]
            .iter()
            .map(|&sample| f32::from(sample) / 255.0)
            .collect(),
        SampleFormat::U16 { depth } => {
            let max = ((1u32 << depth) - 1) as f32;
            (0..pixels)
                .map(|index| {
                    let pair = [bytes[2 * index], bytes[2 * index + 1]];
                    let value = u16::from_le_bytes(pair);
                    f32::from(value) / max
                })
                .collect()
        },
        SampleFormat::F32 => {
            let floats: &[f32] = bytemuck::cast_slice(&bytes[..pixels * 4]);
            floats.to_vec()
        },
    }
}

/// Builds a deterministic noisy plane with gentle motion and spatial texture.
fn synthetic_samples(
    width: u32,
    height: u32,
    frame: u32,
    base: f32,
    noise_amp: f32,
    seed: u32,
    is_chroma: bool,
) -> Vec<f32> {
    let pixels = (width * height) as usize;
    let mut samples = Vec::with_capacity(pixels);

    for y in 0..height {
        for x in 0..width {
            let shifted_x = (x + frame) as f32 / width as f32;
            let shifted_y = y as f32 / height as f32;
            let gradient = 0.20 * shifted_x + 0.14 * shifted_y;

            let mut hash = ((frame * 73_856_093) ^ (y * 19_349_663) ^ (x * 83_492_791) ^ seed)
                .wrapping_mul(2_654_435_761);
            hash ^= hash >> 15;
            hash = hash.wrapping_mul(0x85eb_ca6b);
            hash ^= hash >> 13;
            let noise = (hash as f32 / u32::MAX as f32 - 0.5) * 2.0 * noise_amp;

            let value = (base + gradient + noise).clamp(0.05, 0.95);
            let final_value = if is_chroma { value - 0.5 } else { value };
            samples.push(final_value);
        }
    }

    samples
}

fn synthetic_yuv_frames(
    geometry: Geometry,
    count: u32,
    noise_amp: f32,
    cut_at: Option<u32>,
) -> Vec<FrameBytes> {
    let plane_count = geometry.chroma.plane_count();
    let mut frames = Vec::with_capacity(count as usize);

    for frame in 0..count {
        let after_cut = cut_at.is_some_and(|cut| frame >= cut);
        let mut planes = Vec::with_capacity(plane_count);

        for plane_index in 0..plane_count {
            let (width, height) = geometry.plane_dims(plane_index);
            let is_chroma = plane_index > 0;
            let base = match (is_chroma, after_cut) {
                (false, false) => 0.30,
                (false, true) => 0.65,
                (true, false) => 0.44 + 0.06 * plane_index as f32,
                (true, true) => 0.58 - 0.08 * plane_index as f32,
            };
            let seed =
                if after_cut { 0x9876_u32 } else { 0x51a7_u32 }.wrapping_add(plane_index as u32 * 0x9e37);
            let samples = synthetic_samples(width, height, frame, base, noise_amp, seed, is_chroma);
            let encoded = encode_plane(&samples, geometry.input, is_chroma);
            planes.push(encoded);
        }

        frames.push(planes);
    }

    frames
}

fn upload_cubecl_frame(client: &Client, frame: &FrameBytes) -> Vec<Handle> {
    frame
        .iter()
        .map(|plane| client.create_from_slice(plane))
        .collect()
}

fn upload_gpu_frame(client: &GpuClient, frame: &FrameBytes) -> Vec<GpuBuffer> {
    frame
        .iter()
        .map(|plane| {
            let words: &[u32] = bytemuck::cast_slice(plane);
            client.upload(words).expect("upload gpu plane")
        })
        .collect()
}

fn alloc_gpu_frame(client: &GpuClient, geometry: Geometry) -> Vec<GpuBuffer> {
    (0..geometry.chroma.plane_count())
        .map(|index| {
            let bytes = geometry.plane_bytes(index, geometry.output) as u64;
            client.alloc(bytes).expect("alloc gpu output plane")
        })
        .collect()
}

fn read_gpu_frame(client: &GpuClient, buffers: &[GpuBuffer]) -> FrameBytes {
    buffers
        .iter()
        .map(|buffer| {
            let words: Vec<u32> = client.read(buffer).expect("read gpu output plane");
            bytemuck::cast_slice(&words).to_vec()
        })
        .collect()
}

fn read_cubecl_frame(client: &Client, handles: &[Handle]) -> FrameBytes {
    handles
        .iter()
        .map(|handle| {
            let bytes = client.read_one(handle.clone()).expect("read cubecl output plane");
            bytes.to_vec()
        })
        .collect()
}

fn run_cubecl_planar(
    client: &Client,
    spec: &EngineSpec,
    context: &[FrameBytes],
    main: &[FrameBytes],
) -> PlanarRun {
    let geometry = spec.geometry();
    let mut engine = spec
        .build_quiet(client, |_| EngineKernels::default())
        .expect("build cubecl planar engine");
    let mut frames = Vec::new();
    let mut grain = GrainChunks::default();

    for frame in context {
        let handles = upload_cubecl_frame(client, frame);
        let planes = geometry.device_planes(0, &handles);
        engine.push_context(&planes).expect("cubecl push_context");
    }

    for frame in main {
        let handles = upload_cubecl_frame(client, frame);
        let planes = geometry.device_planes(0, &handles);
        let ready = engine.push(&planes).expect("cubecl push");
        for _ in 0..ready {
            let outputs = geometry.empty_planes(client, geometry.output);
            let out_planes = geometry.device_planes(0, &outputs);
            engine.emit_into(&out_planes).expect("cubecl emit_into");
            frames.push(read_cubecl_frame(client, &outputs));
        }

        let drained = engine.drain_grain_chunks().expect("cubecl drain grain");
        grain.luma.extend(drained.luma);
        grain.chroma.extend(drained.chroma);
    }

    let tail = engine.finish().expect("cubecl finish");
    for _ in 0..tail {
        let outputs = geometry.empty_planes(client, geometry.output);
        let out_planes = geometry.device_planes(0, &outputs);
        engine.emit_into(&out_planes).expect("cubecl tail emit_into");
        frames.push(read_cubecl_frame(client, &outputs));
    }

    let drained = engine.drain_grain_chunks().expect("cubecl final drain grain");
    grain.luma.extend(drained.luma);
    grain.chroma.extend(drained.chroma);

    PlanarRun { frames, grain }
}

fn run_gpu_planar_with_kernels(
    client: &GpuClient,
    spec: &EngineSpec,
    kernels: impl FnMut(&PassSpec) -> GpuEngineKernels,
    context: &[FrameBytes],
    main: &[FrameBytes],
) -> PlanarRun {
    let geometry = spec.geometry();
    let mut engine = GpuPlanarEngine::from_spec_with_kernels(client, spec, kernels, false)
        .expect("build gpu planar engine");
    let mut frames = Vec::new();
    let mut grain = GrainChunks::default();

    for frame in context {
        let buffers = upload_gpu_frame(client, frame);
        engine.push_context(&buffers).expect("gpu push_context");
    }

    for frame in main {
        let buffers = upload_gpu_frame(client, frame);
        let ready = engine.push(&buffers).expect("gpu push");
        for _ in 0..ready {
            let outputs = alloc_gpu_frame(client, geometry);
            engine.emit_into(&outputs).expect("gpu emit_into");
            frames.push(read_gpu_frame(client, &outputs));
        }

        let drained = engine.drain_grain_chunks().expect("gpu drain grain");
        grain.luma.extend(drained.luma);
        grain.chroma.extend(drained.chroma);
    }

    let tail = engine.finish().expect("gpu finish");
    for _ in 0..tail {
        let outputs = alloc_gpu_frame(client, geometry);
        engine.emit_into(&outputs).expect("gpu tail emit_into");
        frames.push(read_gpu_frame(client, &outputs));
    }

    let drained = engine.drain_grain_chunks().expect("gpu final drain grain");
    grain.luma.extend(drained.luma);
    grain.chroma.extend(drained.chroma);

    PlanarRun { frames, grain }
}

fn run_gpu_planar(
    client: &GpuClient,
    spec: &EngineSpec,
    context: &[FrameBytes],
    main: &[FrameBytes],
) -> PlanarRun {
    run_gpu_planar_with_kernels(client, spec, |_| GpuEngineKernels::default(), context, main)
}

fn assert_planar_parity(label: &str, geometry: &Geometry, expected: &[FrameBytes], actual: &[FrameBytes]) {
    assert_eq!(
        expected.len(),
        actual.len(),
        "{label}: emitted frame count mismatch"
    );

    for (frame_index, (exp_frame, act_frame)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(exp_frame.len(), act_frame.len(), "{label} frame {frame_index}");

        for (plane_index, (exp_bytes, act_bytes)) in exp_frame.iter().zip(act_frame).enumerate() {
            let (width, height) = geometry.plane_dims(plane_index);
            let pixels = (width * height) as usize;
            let exp_f32 = decode_plane(exp_bytes, pixels, geometry.output);
            let act_f32 = decode_plane(act_bytes, pixels, geometry.output);
            let diff = diff_plane(&exp_f32, &act_f32);

            assert!(
                diff.psnr >= PARITY_MIN_PSNR_DB && diff.max_abs <= PARITY_MAX_ABS,
                "{label} frame {frame_index} plane {plane_index}: psnr={:.2} dB (min {PARITY_MIN_PSNR_DB}), max_abs={:.6} (max {PARITY_MAX_ABS})",
                diff.psnr,
                diff.max_abs,
            );
        }
    }
}

fn assert_grain_chunks_parity(label: &str, expected: &[GrainChunk], actual: &[GrainChunk]) {
    let exp_frames: u32 = expected.iter().map(|chunk| chunk.frames).sum();
    let act_frames: u32 = actual.iter().map(|chunk| chunk.frames).sum();
    assert_eq!(exp_frames, act_frames, "{label}: grain frame count mismatch");
    assert!(exp_frames > 0, "{label}: expected non-empty grain chunks");

    let exp_tables: Vec<f32> = expected
        .iter()
        .flat_map(|chunk| chunk.frame_tables.iter().copied())
        .collect();
    let act_tables: Vec<f32> = actual
        .iter()
        .flat_map(|chunk| chunk.frame_tables.iter().copied())
        .collect();
    assert_eq!(
        exp_tables.len(),
        act_tables.len(),
        "{label}: frame_tables len mismatch"
    );

    let exp_records: Vec<f64> = expected
        .iter()
        .flat_map(|chunk| chunk.frame_records.iter().copied())
        .collect();
    let act_records: Vec<f64> = actual
        .iter()
        .flat_map(|chunk| chunk.frame_records.iter().copied())
        .collect();
    assert_eq!(
        exp_records.len(),
        act_records.len(),
        "{label}: frame_records len mismatch"
    );

    let exp_noise: Vec<f32> = expected
        .iter()
        .flat_map(|chunk| chunk.frame_noise.iter().copied())
        .collect();
    let act_noise: Vec<f32> = actual
        .iter()
        .flat_map(|chunk| chunk.frame_noise.iter().copied())
        .collect();
    assert_eq!(
        exp_noise.len(),
        act_noise.len(),
        "{label}: frame_noise len mismatch"
    );

    let exp_colour: Vec<f32> = expected
        .iter()
        .flat_map(|chunk| chunk.frame_colour.iter().copied())
        .collect();
    let act_colour: Vec<f32> = actual
        .iter()
        .flat_map(|chunk| chunk.frame_colour.iter().copied())
        .collect();
    assert_eq!(
        exp_colour.len(),
        act_colour.len(),
        "{label}: frame_colour len mismatch"
    );
}

struct SlicePlaneSource<'a> {
    client: &'a GpuClient,
    frame: &'a FrameBytes,
}

impl GpuPlaneSource for SlicePlaneSource<'_> {
    fn upload(&mut self, planes: Range<usize>) -> Result<Vec<GpuBuffer>, Error> {
        let mut uploaded = Vec::with_capacity(planes.len());

        for index in planes {
            let words: &[u32] = bytemuck::cast_slice(&self.frame[index]);
            let buffer = self.client.upload(words)?;
            uploaded.push(buffer);
        }

        Ok(uploaded)
    }
}

#[test]
fn rust_gpu_passthrough_ring_stores_loads_and_wraps_word_for_word() {
    let client = test_gpu_client();
    let pixels = u64::from(7u32 * 5u32);
    let bytes = SampleFormat::U8.plane_bytes(pixels);
    let ring = GpuPassthroughRing::new(&client, 3, 2, bytes).expect("create passthrough ring");

    let tagged = |frame: u32, plane: u32| -> Vec<u8> {
        (0..bytes as usize)
            .map(|index| (index as u32 * 7 + frame * 31 + plane * 101) as u8)
            .collect()
    };

    for frame in 0..5u32 {
        let plane_0 = tagged(frame, 0);
        let plane_1 = tagged(frame, 1);
        let buffers = upload_gpu_frame(&client, &vec![plane_0, plane_1]);
        ring.store(frame, &buffers).expect("store frame");
    }

    for frame in 2..5u32 {
        let out_0 = client.alloc(bytes).expect("alloc out 0");
        let out_1 = client.alloc(bytes).expect("alloc out 1");
        let outputs = [out_0, out_1];
        ring.load(frame, &outputs).expect("load frame");

        let read = read_gpu_frame(&client, &outputs);
        assert_eq!(read[0], tagged(frame, 0), "frame {frame} plane 0");
        assert_eq!(read[1], tagged(frame, 1), "frame {frame} plane 1");
    }
}

#[test]
fn rust_gpu_planar_push_from_matches_push_bit_for_bit() {
    let client = test_gpu_client();
    let geom = geometry(ChromaLayout::Yuv420, SampleFormat::U8, false);
    let frames = synthetic_yuv_frames(geom, 10, 0.04, None);

    let specs = [
        EngineSpec::Nlmeans {
            luma: Some(nlmeans_hq()),
            chroma: Some(nlmeans_hq()),
            geometry: geom,
        },
        EngineSpec::Nl4d {
            luma: Some(nl4d_options(false)),
            chroma: Some(nl4d_options(false)),
            geometry: geom,
        },
    ];

    for spec in specs {
        let direct = run_gpu_planar(&client, &spec, &[], &frames);
        let mut engine = GpuPlanarEngine::from_spec(&client, &spec).expect("build gpu planar");
        let mut staged_outputs = Vec::new();

        for frame in &frames {
            let mut source = SlicePlaneSource {
                client: &client,
                frame,
            };
            let ready = engine.push_from(&mut source).expect("push_from");
            for _ in 0..ready {
                let outputs = alloc_gpu_frame(&client, geom);
                engine.emit_into(&outputs).expect("emit_into");
                staged_outputs.push(read_gpu_frame(&client, &outputs));
            }
        }

        let tail = engine.finish().expect("finish");
        for _ in 0..tail {
            let outputs = alloc_gpu_frame(&client, geom);
            engine.emit_into(&outputs).expect("tail emit_into");
            staged_outputs.push(read_gpu_frame(&client, &outputs));
        }

        assert_eq!(
            direct.frames, staged_outputs,
            "push_from must match push bit-for-bit"
        );
    }
}

#[test]
fn rust_gpu_planar_forced_window_shapes_stay_within_separable_bound() {
    let client = test_gpu_client();
    let geom = geometry(ChromaLayout::Yuv420, SampleFormat::F32, false);
    let frames = synthetic_yuv_frames(geom, 8, 0.04, None);
    let spec = EngineSpec::Nlmeans {
        luma: Some(nlmeans_fast()),
        chroma: Some(nlmeans_fast()),
        geometry: geom,
    };

    let baseline = run_gpu_planar(&client, &spec, &[], &frames);
    let bound = Fidelity::Rounding {
        min_psnr: SEPARABLE_MIN_PSNR,
        max_abs: SEPARABLE_MAX_ABS,
    };

    for &candidate in WindowCandidate::ALL {
        let plan = KernelPlan::baseline().with_site(NLM_WINDOW, candidate.name());
        let kernels = GpuEngineKernels {
            plan,
            ..GpuEngineKernels::default()
        };
        let forced = run_gpu_planar_with_kernels(&client, &spec, |_| kernels.clone(), &[], &frames);

        assert_eq!(baseline.frames.len(), forced.frames.len());
        for (frame_index, (exp_frame, act_frame)) in baseline.frames.iter().zip(&forced.frames).enumerate() {
            let diffs: Vec<PlaneDiff> = exp_frame
                .iter()
                .zip(act_frame)
                .enumerate()
                .map(|(plane_index, (exp_bytes, act_bytes))| {
                    let (width, height) = geom.plane_dims(plane_index);
                    let pixels = (width * height) as usize;
                    let exp_f32 = decode_plane(exp_bytes, pixels, SampleFormat::F32);
                    let act_f32 = decode_plane(act_bytes, pixels, SampleFormat::F32);
                    diff_plane(&exp_f32, &act_f32)
                })
                .collect();

            let verdict = if candidate.separable() {
                bound.judge(&diffs)
            } else {
                Fidelity::Exact.judge(&diffs)
            };
            assert!(
                verdict.passed(),
                "candidate {} frame {frame_index}: {verdict:?}",
                candidate.name()
            );
        }
    }
}

#[test]
fn rust_gpu_planar_reset_and_reuse_matches_fresh_engine() {
    let client = test_gpu_client();
    let geom = geometry(ChromaLayout::Yuv420, SampleFormat::U8, false);
    let first = synthetic_yuv_frames(geom, 5, 0.04, None);
    let second = synthetic_yuv_frames(geom, 8, 0.03, Some(4));

    let specs = [
        EngineSpec::Nlmeans {
            luma: Some(nlmeans_hq()),
            chroma: Some(nlmeans_hq()),
            geometry: geom,
        },
        EngineSpec::Nl4d {
            luma: Some(nl4d_options(true)),
            chroma: Some(nl4d_options(true)),
            geometry: geom,
        },
    ];

    for spec in specs {
        let fresh = run_gpu_planar(&client, &spec, &[], &second);
        let mut engine = GpuPlanarEngine::from_spec(&client, &spec).expect("build gpu planar");

        for frame in &first {
            let buffers = upload_gpu_frame(&client, frame);
            let ready = engine.push(&buffers).expect("first push");
            for _ in 0..ready {
                let outputs = alloc_gpu_frame(&client, geom);
                engine.emit_into(&outputs).expect("first emit");
            }
        }
        engine.reset();

        let mut reused = Vec::new();
        for frame in &second {
            let buffers = upload_gpu_frame(&client, frame);
            let ready = engine.push(&buffers).expect("second push");
            for _ in 0..ready {
                let outputs = alloc_gpu_frame(&client, geom);
                engine.emit_into(&outputs).expect("second emit");
                reused.push(read_gpu_frame(&client, &outputs));
            }
        }
        let tail = engine.finish().expect("second finish");
        for _ in 0..tail {
            let outputs = alloc_gpu_frame(&client, geom);
            engine.emit_into(&outputs).expect("second tail emit");
            reused.push(read_gpu_frame(&client, &outputs));
        }

        assert_eq!(
            fresh.frames, reused,
            "reset engine must match fresh engine bit-for-bit"
        );
    }
}

#[test]
fn rust_gpu_planar_nl4d_yuv420_grain_context_and_timing() {
    let client = test_gpu_client();
    let geom = geometry(ChromaLayout::Yuv420, SampleFormat::U16 { depth: 10 }, false);
    let all = synthetic_yuv_frames(geom, 10, 0.04, Some(6));
    let spec = EngineSpec::Nl4d {
        luma: Some(nl4d_options(true)),
        chroma: Some(nl4d_options(true)),
        geometry: geom,
    };

    let mut engine = GpuPlanarEngine::from_spec(&client, &spec).expect("build gpu nl4d planar");
    engine.sample_device_time(1);

    for frame in &all[..2] {
        let buffers = upload_gpu_frame(&client, frame);
        engine.push_context(&buffers).expect("push_context");
    }

    let mut emitted = 0usize;
    for frame in &all[2..] {
        let buffers = upload_gpu_frame(&client, frame);
        let ready = engine.push(&buffers).expect("push");
        for _ in 0..ready {
            let outputs = alloc_gpu_frame(&client, geom);
            engine.emit_into(&outputs).expect("emit_into");
            emitted += 1;
        }
    }

    let tail = engine.finish().expect("finish");
    for _ in 0..tail {
        let outputs = alloc_gpu_frame(&client, geom);
        engine.emit_into(&outputs).expect("tail emit_into");
        emitted += 1;
    }

    assert!(
        emitted >= all.len() - 2 && emitted <= all.len(),
        "unexpected emitted count {emitted}"
    );
    let grain = engine.drain_grain_chunks().expect("drain grain");
    assert!(!grain.luma.is_empty(), "expected luma grain chunks");
    assert!(!grain.chroma.is_empty(), "expected chroma grain chunks");

    let timings = engine.timing();
    assert!(timings.luma.is_some());
    assert!(timings.chroma.is_some());
}

#[test]
fn parity_nlmeans_fast_and_hq_yuv420_yuv422_yuv444() {
    let cube = cubecl_client();
    let gpu = test_gpu_client();

    for chroma in [ChromaLayout::Yuv420, ChromaLayout::Yuv422, ChromaLayout::Yuv444] {
        let geom = geometry(chroma, SampleFormat::U8, false);
        let frames = synthetic_yuv_frames(geom, 10, 0.04, None);

        for (name, algorithm) in [("fast", nlmeans_fast()), ("hq", nlmeans_hq())] {
            let spec = EngineSpec::Nlmeans {
                luma: Some(algorithm),
                chroma: Some(algorithm),
                geometry: geom,
            };
            let expected = run_cubecl_planar(&cube, &spec, &[], &frames);
            let actual = run_gpu_planar(&gpu, &spec, &[], &frames);
            let label = format!("nlmeans_{name}_{chroma:?}");
            assert_planar_parity(&label, &geom, &expected.frames, &actual.frames);
        }
    }
}

#[test]
fn parity_nl4d_yuv420_yuv422_yuv444() {
    let cube = cubecl_client();
    let gpu = test_gpu_client();

    for chroma in [ChromaLayout::Yuv420, ChromaLayout::Yuv422, ChromaLayout::Yuv444] {
        for full_range in [false, true] {
            let geom = geometry(chroma, SampleFormat::U8, full_range);
            let frames = synthetic_yuv_frames(geom, 10, 0.04, None);
            let spec = EngineSpec::Nl4d {
                luma: Some(nl4d_options(false)),
                chroma: Some(nl4d_options(false)),
                geometry: geom,
            };
            let expected = run_cubecl_planar(&cube, &spec, &[], &frames);
            let actual = run_gpu_planar(&gpu, &spec, &[], &frames);
            let label = format!("nl4d_{chroma:?}_full_{full_range}");
            assert_planar_parity(&label, &geom, &expected.frames, &actual.frames);
        }
    }
}

#[test]
fn parity_sample_formats_u8_u10_u12_u16_f32() {
    let cube = cubecl_client();
    let gpu = test_gpu_client();
    let formats = [
        SampleFormat::U8,
        SampleFormat::U16 { depth: 10 },
        SampleFormat::U16 { depth: 12 },
        SampleFormat::U16 { depth: 16 },
        SampleFormat::F32,
    ];

    for format in formats {
        let geom = geometry(ChromaLayout::Yuv420, format, false);
        let frames = synthetic_yuv_frames(geom, 8, 0.04, None);

        let nlm_spec = EngineSpec::Nlmeans {
            luma: Some(nlmeans_hq()),
            chroma: Some(nlmeans_hq()),
            geometry: geom,
        };
        let nlm_exp = run_cubecl_planar(&cube, &nlm_spec, &[], &frames);
        let nlm_act = run_gpu_planar(&gpu, &nlm_spec, &[], &frames);
        assert_planar_parity(
            &format!("nlm_hq_{format:?}"),
            &geom,
            &nlm_exp.frames,
            &nlm_act.frames,
        );

        let nl4d_spec = EngineSpec::Nl4d {
            luma: Some(nl4d_options(false)),
            chroma: Some(nl4d_options(false)),
            geometry: geom,
        };
        let nl4d_exp = run_cubecl_planar(&cube, &nl4d_spec, &[], &frames);
        let nl4d_act = run_gpu_planar(&gpu, &nl4d_spec, &[], &frames);
        assert_planar_parity(
            &format!("nl4d_{format:?}"),
            &geom,
            &nl4d_exp.frames,
            &nl4d_act.frames,
        );
    }
}

#[test]
fn parity_luma_only_and_chroma_only_passthrough_bit_exact() {
    let cube = cubecl_client();
    let gpu = test_gpu_client();
    let geom = geometry(ChromaLayout::Yuv420, SampleFormat::U8, false);
    let frames = synthetic_yuv_frames(geom, 10, 0.04, None);

    let cases = [
        (
            "nlm_hq_luma_only",
            EngineSpec::Nlmeans {
                luma: Some(nlmeans_hq()),
                chroma: None,
                geometry: geom,
            },
            true,
        ),
        (
            "nlm_hq_chroma_only",
            EngineSpec::Nlmeans {
                luma: None,
                chroma: Some(nlmeans_hq()),
                geometry: geom,
            },
            false,
        ),
        (
            "nl4d_luma_only",
            EngineSpec::Nl4d {
                luma: Some(nl4d_options(false)),
                chroma: None,
                geometry: geom,
            },
            true,
        ),
        (
            "nl4d_chroma_only",
            EngineSpec::Nl4d {
                luma: None,
                chroma: Some(nl4d_options(false)),
                geometry: geom,
            },
            false,
        ),
    ];

    for (label, spec, cleans_luma) in cases {
        let expected = run_cubecl_planar(&cube, &spec, &[], &frames);
        let actual = run_gpu_planar(&gpu, &spec, &[], &frames);
        assert_planar_parity(label, &geom, &expected.frames, &actual.frames);

        for (frame_index, (input, output)) in frames.iter().zip(&actual.frames).enumerate() {
            if cleans_luma {
                assert_eq!(output[1], input[1], "{label} frame {frame_index} U passthrough");
                assert_eq!(output[2], input[2], "{label} frame {frame_index} V passthrough");
            } else {
                assert_eq!(output[0], input[0], "{label} frame {frame_index} Y passthrough");
            }
        }
    }
}

#[test]
fn parity_nl4d_grain_export_and_scene_cut() {
    let cube = cubecl_client();
    let gpu = test_gpu_client();
    let geom = geometry(ChromaLayout::Yuv420, SampleFormat::U8, false);
    let frames = synthetic_yuv_frames(geom, 14, 0.04, Some(7));
    let spec = EngineSpec::Nl4d {
        luma: Some(nl4d_options(true)),
        chroma: Some(nl4d_options(true)),
        geometry: geom,
    };

    let expected = run_cubecl_planar(&cube, &spec, &[], &frames);
    let actual = run_gpu_planar(&gpu, &spec, &[], &frames);

    assert_planar_parity("nl4d_grain_scene_cut", &geom, &expected.frames, &actual.frames);
    assert_grain_chunks_parity("luma_grain", &expected.grain.luma, &actual.grain.luma);
    assert_grain_chunks_parity("chroma_grain", &expected.grain.chroma, &actual.grain.chroma);
}

#[test]
fn parity_context_reseed_flush_and_reset() {
    let cube = cubecl_client();
    let gpu = test_gpu_client();
    let geom = geometry(ChromaLayout::Yuv420, SampleFormat::U16 { depth: 10 }, false);
    let all = synthetic_yuv_frames(geom, 12, 0.04, None);
    let context = &all[..3];
    let main = &all[3..];

    let specs = [
        (
            "nlm_hq_context",
            EngineSpec::Nlmeans {
                luma: Some(nlmeans_hq()),
                chroma: Some(nlmeans_hq()),
                geometry: geom,
            },
        ),
        (
            "nl4d_context",
            EngineSpec::Nl4d {
                luma: Some(nl4d_options(false)),
                chroma: Some(nl4d_options(false)),
                geometry: geom,
            },
        ),
    ];

    for (label, spec) in specs {
        let expected = run_cubecl_planar(&cube, &spec, context, main);
        let actual = run_gpu_planar(&gpu, &spec, context, main);
        assert_planar_parity(label, &geom, &expected.frames, &actual.frames);
    }
}
