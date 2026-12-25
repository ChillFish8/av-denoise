use std::fs::File;
use std::io::Write;

use super::synthetic::{ar_field, left_weights};
use crate::avds::{AvdsMeta, PlanesMeasured, av1_table, read_avds, rows_from_scenes, write_avds};
use crate::bench_api::HostIo;
use crate::gpu::{Device, GpuClient};
use crate::grain::consts::LUMA_SIGMA_LEN;
use crate::grain::{FitOptions, GrainChunk, SceneGrain, StaticGrain, build_table};
use crate::nl4d::{Nl4dDenoiser, Nl4dParams};
use crate::options::{ChannelMode, HqParams};
use crate::{ChromaLayout, ChromaSiting};

fn test_gpu_client() -> GpuClient {
    GpuClient::open(Device::default()).expect("open Vulkan GPU client for overhaul_e2e tests")
}

fn run_luma_clip(frames: &[Vec<f32>], width: u32, height: u32, pinned_sigma: Option<f32>) -> Vec<GrainChunk> {
    let client = test_gpu_client();
    let hq = match pinned_sigma {
        Some(sigma) => HqParams::with_sigma(sigma),
        None => HqParams::default(),
    };
    let params = Nl4dParams {
        channels: ChannelMode::Luma,
        hq,
        temporal_radius: 2,
        grain_data: true,
        ..Nl4dParams::default()
    };
    let mut denoiser = Nl4dDenoiser::new(&client, params, width, height).expect("create luma denoiser");
    for frame in frames {
        denoiser.push_frame(frame);
        let _ = denoiser.denoise().expect("denoise frame");
    }
    denoiser.flush(|_| {}).expect("flush denoiser");
    denoiser.drain_grain_chunks().expect("drain grain chunks")
}

#[test]
fn e2e_dark_coarse_grain_and_held_twos_produce_spike_free_sigma_and_table() {
    let width = 256_u32;
    let height = 192_u32;
    let pixels = (width * height) as usize;
    let true_sigma = 4.0 / 255.0;
    let weights = left_weights();

    // Smooth dark background ramping gently across 24..48 codes (normalized 24/255..48/255).
    let mut background = vec![0.0_f32; pixels];
    for py in 0..height {
        for px in 0..width {
            let frac_x = px as f32 / (width - 1) as f32;
            let frac_y = py as f32 / (height - 1) as f32;
            background[(py * width + px) as usize] = (24.0 + 16.0 * frac_x + 8.0 * frac_y) / 255.0;
        }
    }

    let mut frames: Vec<Vec<f32>> = Vec::with_capacity(24);
    for idx in 0..24_u64 {
        if (10..18).contains(&idx) && idx % 2 == 1 {
            // Held-on-2s repeat: exact duplicate of previous frame.
            frames.push(frames.last().expect("prev frame").clone());
            continue;
        }

        let grain = ar_field(&weights, width as usize, height as usize, 9100 + idx);
        let mut frame = vec![0.0_f32; pixels];
        for py in 0..height {
            for px in 0..width {
                let pos = (py * width + px) as usize;
                // Frames 18..24 introduce an abrupt motion-failure high-contrast moving bar.
                let base = if idx >= 18 {
                    let bar_x = ((idx - 18) * 37) as u32 % width;
                    if px >= bar_x && px < (bar_x + 24).min(width) {
                        0.45_f32
                    } else {
                        background[pos]
                    }
                } else {
                    background[pos]
                };
                frame[pos] = (base + (grain[pos] * true_sigma) as f32).clamp(0.0, 1.0);
            }
        }
        frames.push(frame);
    }

    let chunks = run_luma_clip(&frames, width, height, None);
    let mut frame_sigmas = Vec::new();
    for chunk in &chunks {
        let (rows, _) = chunk.frame_sigma.as_chunks::<LUMA_SIGMA_LEN>();
        for row in rows {
            frame_sigmas.push(f64::from(row[0]));
        }
    }
    assert_eq!(
        frame_sigmas.len(),
        frames.len(),
        "every frame should report a sigma"
    );

    // Zero upward spikes across the entire clip (including held-on-2s and motion-failure burst).
    let max_sigma = frame_sigmas.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        max_sigma <= 1.35 * true_sigma,
        "unexpected upward sigma spike: max={:.3} codes vs 1.35 * true={:.3} codes (sigmas={:?})",
        max_sigma * 255.0,
        1.35 * true_sigma * 255.0,
        frame_sigmas.iter().map(|s| s * 255.0).collect::<Vec<_>>()
    );

    // Calm dark coarse-grain frames (2..10) must recover true_sigma within 20% (no Nyquist under-read).
    let mut calm_sigmas: Vec<f64> = frame_sigmas[2..10].to_vec();
    calm_sigmas.sort_by(f64::total_cmp);
    let calm_median = calm_sigmas[calm_sigmas.len() / 2];
    let rel_err = (calm_median - true_sigma).abs() / true_sigma;
    assert!(
        rel_err <= 0.20,
        "coarse dark grain median {:.3} codes diverged >20% from true {:.3} codes (rel_err={rel_err:.3})",
        calm_median * 255.0,
        true_sigma * 255.0
    );

    // build_table must produce a valid filmgrn1 table.
    let scene = SceneGrain {
        first_frame: 0,
        chunks,
        chroma_chunks: Vec::new(),
    };
    let table = build_table(&[scene], (24000, 1001), &FitOptions::default()).expect("build table");
    assert!(
        table.text.starts_with("filmgrn1\n"),
        "table must start with filmgrn1 header"
    );
    assert!(
        table.text.contains("\nE "),
        "table must contain at least one grain entry"
    );
}

fn roundtrip_avds_and_build_frozen_table(chunks: Vec<GrainChunk>, width: u32, height: u32) -> String {
    let scene = SceneGrain {
        first_frame: 0,
        chunks,
        chroma_chunks: Vec::new(),
    };
    let rows = rows_from_scenes(&[scene]);
    let meta = AvdsMeta {
        writer: "av-denoise overhaul_e2e".to_owned(),
        frame_rate: (24000, 1001),
        width,
        height,
        bit_depth: Some(10),
        subsampling: ChromaLayout::Yuv420,
        chroma_siting: ChromaSiting::Left,
        frames: rows.len() as u64,
        planes_measured: PlanesMeasured::Luma,
    };

    let mut bytes = Vec::new();
    write_avds(&mut bytes, &meta, &rows).expect("write v2.1 avds");
    let mut tmp = tempfile::tempfile().expect("create temp avds file");
    tmp.write_all(&bytes).expect("write temp avds");
    drop(bytes);
    let file: File = tmp;

    let (read_meta, read_rows) = read_avds(file).expect("read v2.1 avds");
    let options = FitOptions {
        static_grain: StaticGrain::All,
        ..FitOptions::default()
    };
    let table = av1_table(&read_meta, read_rows, &options).expect("build frozen table from v2.1 avds");
    table.text
}

fn parse_first_lag1_ar_weight(table_text: &str) -> f64 {
    let mut ar_shift = None;
    let mut c_y_last = None;
    for line in table_text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("p ") {
            let nums: Vec<i32> = rest
                .split_whitespace()
                .map(|tok| tok.parse().expect("parse p int"))
                .collect();
            ar_shift = Some(nums[0] + 6);
        } else if let Some(rest) = trimmed.strip_prefix("cY ") {
            let nums: Vec<i32> = rest
                .split_whitespace()
                .map(|tok| tok.parse().expect("parse cY int"))
                .collect();
            c_y_last = nums.last().copied();
            break;
        }
    }

    let shift = ar_shift.expect("found p line");
    let coeff = c_y_last.expect("found cY line");
    f64::from(coeff) / f64::from(1_i32 << shift)
}

#[test]
fn e2e_frozen_still_and_moving_segments_keep_consistent_ar_coarseness() {
    let width = 256_u32;
    let height = 192_u32;
    let pixels = (width * height) as usize;
    let true_sigma = 3.0 / 255.0;
    let weights = left_weights();
    let static_grain = ar_field(&weights, width as usize, height as usize, 9200);

    // Still clip: 8 identical frames (mv == 0 everywhere, so temporal AR gets zero difference).
    let mut still_frame = vec![0.0_f32; pixels];
    for py in 0..height {
        for px in 0..width {
            let pos = (py * width + px) as usize;
            let base = (112.0 + 4.0 * (px as f32 / width as f32)) / 255.0;
            still_frame[pos] = (base + (static_grain[pos] * true_sigma) as f32).clamp(0.0, 1.0);
        }
    }
    let still_frames = vec![still_frame; 8];

    // Panning clip: gentle smooth shading pans 2 px/frame while static grain overlay stays frozen.
    let mut moving_frames = Vec::with_capacity(8);
    for idx in 0..8_u32 {
        let mut frame = vec![0.0_f32; pixels];
        let shift = (idx * 2) as f32;
        for py in 0..height {
            for px in 0..width {
                let pos = (py * width + px) as usize;
                let phase = ((px as f32 + shift) * std::f32::consts::TAU / 128.0).sin();
                let base = (112.0 + 4.0 * phase) / 255.0;
                frame[pos] = (base + (static_grain[pos] * true_sigma) as f32).clamp(0.0, 1.0);
            }
        }
        moving_frames.push(frame);
    }

    // Pin sigma strong enough for 4D DCT to denoise temporally coherent static grain out of
    // `out_t` on both the completely still clip and the panning clip.
    let denoise_sigma = Some((2.5 * true_sigma) as f32);
    let still_chunks = run_luma_clip(&still_frames, width, height, denoise_sigma);
    let moving_chunks = run_luma_clip(&moving_frames, width, height, denoise_sigma);

    let still_spatial_pixels: f64 = still_chunks
        .iter()
        .map(|chunk| chunk.summed_spatial_table().pixels.iter().sum::<f64>())
        .sum();
    assert!(
        still_spatial_pixels > 0.0,
        "still frames must retain full spatial AR coverage, got {still_spatial_pixels}"
    );

    let still_table = roundtrip_avds_and_build_frozen_table(still_chunks, width, height);
    let moving_table = roundtrip_avds_and_build_frozen_table(moving_chunks, width, height);

    let still_lag1 = parse_first_lag1_ar_weight(&still_table);
    let moving_lag1 = parse_first_lag1_ar_weight(&moving_table);
    assert!(
        (still_lag1 - moving_lag1).abs() <= 0.10,
        "still lag-1 AR weight ({still_lag1:.3}) diverged > 0.10 from moving lag-1 AR weight ({moving_lag1:.3})"
    );
}
