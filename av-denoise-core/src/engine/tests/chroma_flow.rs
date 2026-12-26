use std::ops::Range;

use crate::engine::planar::PlanarEngine;
use crate::engine::{ChromaLayout, ChromaSiting, EngineSpec, Geometry, PlaneSource, SampleFormat};
use crate::error::Error;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::nl4d::Nl4dOptions;
use crate::nlmeans::{NlmeansAlgorithm, NlmeansHqOptions, NlmeansOptions};
use crate::options::{DenoisingMode, HqParams};
use crate::testing::test_gpu_client;

fn hash_unit(index: u32, seed: u32) -> f32 {
    let mut state = index
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(seed.wrapping_mul(0x85EB_CA6B));
    state ^= state >> 15;
    state = state.wrapping_mul(0x2C1B_3C6D);
    state ^= state >> 12;
    state = state.wrapping_mul(0x297A_2D39);
    state ^= state >> 15;

    (state as f32 + 0.5) / (u32::MAX as f32 + 1.0)
}

fn gaussian_noise(len: usize, sigma: f32, seed: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for idx in (0..len).step_by(2) {
        let u1 = hash_unit(idx as u32, seed).max(1.0e-7);
        let u2 = hash_unit(idx as u32 + 1, seed);
        let radius = (-2.0 * u1.ln()).sqrt() * sigma;
        let angle = std::f32::consts::TAU * u2;
        out.push(radius * angle.cos());
        if out.len() < len {
            out.push(radius * angle.sin());
        }
    }

    out
}

fn ar1_noise(width: usize, height: usize, sigma: f32, rho: f32, seed: u32) -> Vec<f32> {
    let eps = gaussian_noise(width * height, 1.0, seed);
    let scale = (1.0 - rho * rho).sqrt();
    let mut horiz = vec![0.0_f32; width * height];

    for row in 0..height {
        let base = row * width;
        horiz[base] = eps[base];
        for col in 1..width {
            horiz[base + col] = rho * horiz[base + col - 1] + scale * eps[base + col];
        }
    }

    let mut out = vec![0.0_f32; width * height];
    for col in 0..width {
        out[col] = horiz[col];
        for row in 1..height {
            let idx = row * width + col;
            let prev = (row - 1) * width + col;
            out[idx] = rho * out[prev] + scale * horiz[idx];
        }
    }

    for sample in &mut out {
        *sample *= sigma;
    }

    out
}

fn encode_plane(samples: &[f32], format: SampleFormat, chroma: bool) -> Vec<u8> {
    let mut bytes = encode_plane_raw(samples, format, chroma);
    let padded_len = (bytes.len() + 3) & !3;
    bytes.resize(padded_len, 0);
    bytes
}

fn encode_plane_raw(samples: &[f32], format: SampleFormat, chroma: bool) -> Vec<u8> {
    match format {
        SampleFormat::U8 => samples
            .iter()
            .map(|&value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect(),
        SampleFormat::U16 { depth } => {
            let max_code = ((1u32 << depth) - 1) as f32;
            let codes: Vec<u16> = samples
                .iter()
                .map(|&value| (value.clamp(0.0, 1.0) * max_code).round() as u16)
                .collect();
            bytemuck::cast_slice(&codes).to_vec()
        },
        SampleFormat::F32 => {
            let bias = if chroma { 0.5 } else { 0.0 };
            let encoded: Vec<f32> = samples
                .iter()
                .map(|&value| value.clamp(0.0, 1.0) - bias)
                .collect();
            bytemuck::cast_slice(&encoded).to_vec()
        },
    }
}

fn upload_bytes(client: &GpuClient, planes: &[Vec<u8>]) -> Vec<GpuBuffer> {
    planes
        .iter()
        .map(|plane| client.upload(plane).expect("upload plane bytes"))
        .collect()
}

fn alloc_outputs(client: &GpuClient, geometry: Geometry) -> Vec<GpuBuffer> {
    (0..geometry.chroma.plane_count())
        .map(|index| {
            let bytes = geometry.plane_bytes(index, geometry.output) as u64;
            client.alloc(bytes).expect("alloc output plane")
        })
        .collect()
}

fn read_outputs(client: &GpuClient, buffers: &[GpuBuffer], geometry: Geometry) -> Vec<Vec<u8>> {
    buffers
        .iter()
        .enumerate()
        .map(|(index, buffer)| {
            let bytes = geometry.plane_bytes(index, geometry.output);
            let mut raw: Vec<u8> = client.read(buffer).expect("read output plane");
            raw.truncate(bytes);
            raw
        })
        .collect()
}

/// Generates a clip with flat `0.5` luma and moving isoluminant chroma bars (`ΔCb/Cr = ±0.25`).
fn isoluminant_clip(geometry: Geometry, frames: usize, neutral_chroma: bool) -> Vec<Vec<Vec<u8>>> {
    let (luma_w, luma_h) = geometry.plane_dims(0);
    let (chroma_w, chroma_h) = geometry.plane_dims(1);
    let sub = geometry.chroma.subsampling();

    (0..frames)
        .map(|frame| {
            let luma = vec![0.5_f32; (luma_w * luma_h) as usize];
            let mut cb = vec![0.5_f32; (chroma_w * chroma_h) as usize];
            let mut cr = vec![0.5_f32; (chroma_w * chroma_h) as usize];

            if !neutral_chroma {
                let shift_luma = (frame as i32) * 4;
                let bar_x0 = (12 + shift_luma) >> sub.shift_x;
                let bar_w = (8 >> sub.shift_x).max(2);
                let bar_y0 = (8 >> sub.shift_y).max(2);
                let bar_y1 = chroma_h as i32 - bar_y0;

                for y in bar_y0.max(0)..bar_y1.min(chroma_h as i32) {
                    for x in bar_x0.max(0)..(bar_x0 + bar_w).min(chroma_w as i32) {
                        let idx = (y as u32 * chroma_w + x as u32) as usize;
                        cb[idx] = 0.75;
                        cr[idx] = 0.25;
                    }
                }
            }

            vec![
                encode_plane(&luma, geometry.input, false),
                encode_plane(&cb, geometry.input, true),
                encode_plane(&cr, geometry.input, true),
            ]
        })
        .collect()
}

/// Pushes all frames and emits ready outputs without calling `finish()`, so resident flow ring
/// slots remain inspectable before stream reset.
fn push_all_frames(
    engine: &mut PlanarEngine,
    client: &GpuClient,
    geometry: Geometry,
    clip: &[Vec<Vec<u8>>],
) -> Vec<Vec<Vec<u8>>> {
    let mut outputs = Vec::new();
    for frame in clip {
        let buffers = upload_bytes(client, frame);
        let ready = engine.push(&buffers).expect("push frame");
        for _ in 0..ready {
            let out_bufs = alloc_outputs(client, geometry);
            engine.emit_into(&out_bufs).expect("emit frame");
            outputs.push(read_outputs(client, &out_bufs, geometry));
        }
    }

    outputs
}

fn finish_all_frames(
    engine: &mut PlanarEngine,
    client: &GpuClient,
    geometry: Geometry,
    outputs: &mut Vec<Vec<Vec<u8>>>,
) {
    let tail = engine.finish().expect("finish stream");
    for _ in 0..tail {
        let out_bufs = alloc_outputs(client, geometry);
        engine.emit_into(&out_bufs).expect("emit tail frame");
        outputs.push(read_outputs(client, &out_bufs, geometry));
    }
}

fn pinned_nl4d() -> Nl4dOptions {
    Nl4dOptions {
        temporal_radius: 1,
        spatial_radius: 4,
        sigma: Some(4.0 / 255.0),
        ..Nl4dOptions::default()
    }
}

fn pinned_nlmeans_hq() -> NlmeansAlgorithm {
    NlmeansAlgorithm::Hq(NlmeansHqOptions {
        nlm: NlmeansOptions {
            mode: DenoisingMode::Temporal { radius: 1 },
            ..NlmeansOptions::default()
        },
        hq: HqParams::with_sigma(4.0 / 255.0),
    })
}

struct SliceSource<'a> {
    client: &'a GpuClient,
    frame: &'a [Vec<u8>],
}

impl PlaneSource for SliceSource<'_> {
    fn upload(&mut self, planes: Range<usize>) -> Result<Vec<GpuBuffer>, Error> {
        let mut uploaded = Vec::with_capacity(planes.len());
        for index in planes {
            let buf = self.client.upload(&self.frame[index])?;
            uploaded.push(buf);
        }

        Ok(uploaded)
    }
}

#[test]
fn planar_engine_luma_intent_allocates_zero_chroma_flow_overhead() {
    let client = test_gpu_client();
    let geometry = Geometry {
        width: 96,
        height: 64,
        chroma: ChromaLayout::Yuv420,
        chroma_siting: ChromaSiting::Unknown,
        input: SampleFormat::U8,
        output: SampleFormat::U8,
        full_range: true,
    };

    let active_clip = isoluminant_clip(geometry, 5, false);
    let neutral_clip = isoluminant_clip(geometry, 5, true);

    let specs = [
        EngineSpec::Nl4d {
            luma: Some(pinned_nl4d()),
            chroma: None,
            geometry,
        },
        EngineSpec::Nlmeans {
            luma: Some(pinned_nlmeans_hq()),
            chroma: None,
            geometry,
        },
    ];

    for spec in specs {
        let mut active_engine = PlanarEngine::from_spec(&client, &spec).expect("build active luma engine");
        assert!(!active_engine.chroma_assisted_for_test(), "{spec:?}");
        let mut active_out = push_all_frames(&mut active_engine, &client, geometry, &active_clip);
        assert_eq!(
            active_engine.luma_flow_has_chroma_for_test(),
            Some(false),
            "{spec:?}"
        );
        finish_all_frames(&mut active_engine, &client, geometry, &mut active_out);

        let mut neutral_engine = PlanarEngine::from_spec(&client, &spec).expect("build neutral luma engine");
        assert!(!neutral_engine.chroma_assisted_for_test(), "{spec:?}");
        let mut neutral_out = push_all_frames(&mut neutral_engine, &client, geometry, &neutral_clip);
        assert_eq!(
            neutral_engine.luma_flow_has_chroma_for_test(),
            Some(false),
            "{spec:?}"
        );
        finish_all_frames(&mut neutral_engine, &client, geometry, &mut neutral_out);

        assert_eq!(active_out.len(), active_clip.len(), "{spec:?}");
        for (index, (active, neutral)) in active_out.iter().zip(&neutral_out).enumerate() {
            assert_eq!(
                active[0], neutral[0],
                "{spec:?} frame {index} luma must match bit-for-bit"
            );
        }
    }
}

#[test]
fn planar_engine_noisy_420_chroma_produces_zero_false_cuts() {
    let client = test_gpu_client();
    let geometry = Geometry {
        width: 192,
        height: 128,
        chroma: ChromaLayout::Yuv420,
        chroma_siting: ChromaSiting::Unknown,
        input: SampleFormat::U8,
        output: SampleFormat::U8,
        full_range: true,
    };
    let spec = EngineSpec::Nl4d {
        luma: Some(pinned_nl4d()),
        chroma: Some(pinned_nl4d()),
        geometry,
    };

    let (luma_w, luma_h) = geometry.plane_dims(0);
    let (chroma_w, chroma_h) = geometry.plane_dims(1);
    let frames = 6usize;

    for (label, use_ar1) in [("white_20", false), ("ar1_0.12", true)] {
        let clip: Vec<Vec<Vec<u8>>> = (0..frames)
            .map(|frame| {
                let shift = (frame as f32) * 4.0;
                let mut luma = Vec::with_capacity((luma_w * luma_h) as usize);
                for y in 0..luma_h {
                    for x in 0..luma_w {
                        let sx = x as f32 + shift;
                        let val = 0.5
                            + 0.18 * (sx * 0.08).sin() * (y as f32 * 0.07).cos()
                            + 0.08 * (sx * 0.21 + y as f32 * 0.15).sin();
                        luma.push(val.clamp(0.05, 0.95));
                    }
                }

                let seed_cb = 1000 + frame as u32 * 2;
                let seed_cr = 1001 + frame as u32 * 2;
                let (noise_cb, noise_cr) = if use_ar1 {
                    (
                        ar1_noise(chroma_w as usize, chroma_h as usize, 0.12, 0.5, seed_cb),
                        ar1_noise(chroma_w as usize, chroma_h as usize, 0.12, 0.5, seed_cr),
                    )
                } else {
                    (
                        gaussian_noise((chroma_w * chroma_h) as usize, 20.0 / 255.0, seed_cb),
                        gaussian_noise((chroma_w * chroma_h) as usize, 20.0 / 255.0, seed_cr),
                    )
                };

                let cb: Vec<f32> = noise_cb
                    .into_iter()
                    .map(|noise| (0.5 + noise).clamp(0.0, 1.0))
                    .collect();
                let cr: Vec<f32> = noise_cr
                    .into_iter()
                    .map(|noise| (0.5 + noise).clamp(0.0, 1.0))
                    .collect();

                vec![
                    encode_plane(&luma, geometry.input, false),
                    encode_plane(&cb, geometry.input, true),
                    encode_plane(&cr, geometry.input, true),
                ]
            })
            .collect();

        let mut engine = PlanarEngine::from_spec(&client, &spec).expect("build noisy 420 engine");
        assert!(engine.chroma_assisted_for_test(), "{label}");
        let mut outputs = push_all_frames(&mut engine, &client, geometry, &clip);
        assert_eq!(engine.luma_flow_has_chroma_for_test(), Some(true), "{label}");
        assert_eq!(
            engine.luma_flow_cut_count_for_test(&client),
            0,
            "{label}: heavy chroma grain must produce zero false cuts"
        );
        finish_all_frames(&mut engine, &client, geometry, &mut outputs);
        assert_eq!(outputs.len(), frames, "{label}");
    }
}

#[test]
fn planar_engine_chroma_flow_handles_subsamplings_odd_dims_and_formats() {
    let client = test_gpu_client();

    let layouts = [ChromaLayout::Yuv420, ChromaLayout::Yuv422, ChromaLayout::Yuv444];
    let formats = [
        SampleFormat::U8,
        SampleFormat::U16 { depth: 10 },
        SampleFormat::F32,
    ];

    for layout in layouts {
        for format in formats {
            let geometry = Geometry {
                width: 65,
                height: 49,
                chroma: layout,
                chroma_siting: ChromaSiting::Unknown,
                input: format,
                output: format,
                full_range: true,
            };
            let clip = isoluminant_clip(geometry, 4, false);

            for (label, luma_on) in [("luma_chroma", true), ("chroma_only", false)] {
                let spec = EngineSpec::Nl4d {
                    luma: luma_on.then(pinned_nl4d),
                    chroma: Some(pinned_nl4d()),
                    geometry,
                };
                let mut engine = PlanarEngine::from_spec(&client, &spec).expect("build odd-dim engine");
                assert!(engine.chroma_assisted_for_test(), "{layout:?} {format:?} {label}");

                let mut outputs = push_all_frames(&mut engine, &client, geometry, &clip);
                assert_eq!(
                    engine.luma_flow_has_chroma_for_test(),
                    Some(true),
                    "{layout:?} {format:?} {label}"
                );
                assert_eq!(
                    engine.luma_flow_cut_count_for_test(&client),
                    0,
                    "{layout:?} {format:?} {label}: unexpected false cut"
                );
                finish_all_frames(&mut engine, &client, geometry, &mut outputs);
                assert_eq!(outputs.len(), clip.len(), "{layout:?} {format:?} {label}");

                if format == SampleFormat::F32 {
                    for (frame_idx, frame) in outputs.iter().enumerate() {
                        for (plane_idx, plane) in frame.iter().enumerate() {
                            let samples: &[f32] = bytemuck::cast_slice(plane);
                            assert!(
                                samples.iter().all(|sample| sample.is_finite()),
                                "{layout:?} {format:?} {label} frame {frame_idx} plane {plane_idx} has non-finite sample"
                            );
                        }
                    }
                }
            }
        }
    }

    // Verify `push_from` bit-exact parity against `push` on pinned-sigma Nlmeans::Hq (`colour.is_none()`).
    let geometry = Geometry {
        width: 65,
        height: 49,
        chroma: ChromaLayout::Yuv420,
        chroma_siting: ChromaSiting::Unknown,
        input: SampleFormat::U8,
        output: SampleFormat::U8,
        full_range: true,
    };
    let clip = isoluminant_clip(geometry, 5, false);
    let spec = EngineSpec::Nlmeans {
        luma: Some(pinned_nlmeans_hq()),
        chroma: Some(pinned_nlmeans_hq()),
        geometry,
    };

    let mut push_engine = PlanarEngine::from_spec(&client, &spec).expect("build push engine");
    let mut push_out = push_all_frames(&mut push_engine, &client, geometry, &clip);
    assert_eq!(push_engine.luma_flow_has_chroma_for_test(), Some(true));
    assert_eq!(push_engine.luma_flow_cut_count_for_test(&client), 0);
    finish_all_frames(&mut push_engine, &client, geometry, &mut push_out);

    let mut staged_engine = PlanarEngine::from_spec(&client, &spec).expect("build staged engine");
    let mut staged_out = Vec::new();
    for frame in &clip {
        let mut source = SliceSource {
            client: &client,
            frame,
        };
        let ready = staged_engine.push_from(&mut source).expect("push_from frame");
        for _ in 0..ready {
            let out_bufs = alloc_outputs(&client, geometry);
            staged_engine.emit_into(&out_bufs).expect("emit staged frame");
            staged_out.push(read_outputs(&client, &out_bufs, geometry));
        }
    }
    assert_eq!(staged_engine.luma_flow_has_chroma_for_test(), Some(true));
    assert_eq!(staged_engine.luma_flow_cut_count_for_test(&client), 0);
    finish_all_frames(&mut staged_engine, &client, geometry, &mut staged_out);

    assert_eq!(staged_out, push_out, "push_from must match push bit-for-bit");
}
