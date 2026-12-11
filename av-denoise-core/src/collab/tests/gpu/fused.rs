use std::f32::consts::LN_2;

use crate::bench_api::grain_autocov::decaying_grain_table;
use crate::collab::constants::{
    ACCUM_SCALE,
    Centre,
    CollabVariant,
    MEMBER_WORDS,
    Walk,
    cross_frame_accum_scale,
    dct_noise_profile,
    expand_weight_map,
    kaiser_window,
    weight_scale,
};
use crate::collab::geometry::{cell_map_len, ref_count};
use crate::collab::gpu::aggregate::{CollabAccumulators, CollabFrame};
use crate::collab::gpu::filter::CollabFilterLaunch;
use crate::collab::gpu::fused::CollabFusedLaunch;
use crate::collab::gpu::search::CollabSearchLaunch;
use crate::collab::tests::helpers::noisy_flat_field;
use crate::collab::{PATCH_SIZE, grid_frames};
use crate::gpu::parity::assert_same_bits;
use crate::gpu::{GpuError, WORD_BYTES};
use crate::nl4d::nl4d_pool_ratio;
use crate::nlmeans::ChannelMode;
use crate::noise::colour::{COLOUR_CELLS, COLOUR_MEAN_FIELDS};
use crate::noise::{DERIVED_WORDS, DerivedValues, GRAIN_AUTOCOV_WORDS};
use crate::testing::test_gpu_client;
use crate::tune::SiteCandidate;
use crate::tune::sites::SearchVariant;

fn uniform_colour_tables(channels: usize, value: f32) -> Vec<f32> {
    vec![value; channels * COLOUR_CELLS as usize]
}

fn split_colour_means(width: u32, height: u32, luma: f32, cb: f32, cr: f32) -> Vec<f32> {
    let blocks_x = width.div_ceil(16) as usize;
    let blocks_y = height.div_ceil(16) as usize;
    let fields = COLOUR_MEAN_FIELDS as usize;
    let mut means = Vec::with_capacity(blocks_x * blocks_y * fields);

    for _ in 0..(blocks_x * blocks_y) {
        means.push(luma);
        means.push(cb);
        means.push(cr);
    }

    means
}

/// Normalises slot `centre_slot` of `accum` and `wsum` on `gpu` for pixel parity checks.
#[test]
fn fused_equals_split_on_rust_gpu() {
    let gpu = test_gpu_client();
    let has_f16 = gpu.properties().supports_f16;
    let search_types: &[bool] = if has_f16 { &[false, true] } else { &[false] };

    for &mode in &[ChannelMode::Luma, ChannelMode::Chroma] {
        let channels = mode.count();
        for &radius in &[1u32, 2u32] {
            let (width, height) = (41u32, 23u32);
            let frames = 2 * radius + 1;
            let pixels = (width * height) as usize;
            let refs = ref_count(width, height);
            let accum_len = pixels * channels as usize * frames as usize;
            let wsum_len = pixels * frames as usize;

            let ring_host = synthetic_ring(width, height, channels, frames);
            let blocks_x = width.div_ceil(8);
            let blocks_y = height.div_ceil(8);
            let conf_stride = blocks_x * blocks_y;
            let mv_stride = conf_stride * 2;
            let neighbours = (2 * radius) as usize;

            let mv_host = vec![0i32; neighbours * mv_stride as usize];
            let conf_host = vec![0.9f32; neighbours * conf_stride as usize];
            let slots_host: Vec<u32> = (0..frames).filter(|&slot| slot != radius).collect();

            let profile = dct_noise_profile(0.2);
            let kaiser = kaiser_window(2.0);
            let derived = derived_noise_words(0.02, &profile);
            let grain_table = decaying_grain_table(0.08);
            let map_len = cell_map_len(width, height);
            let map_values: Vec<f32> = (0..map_len).map(|i| 3.0 + (i % 5) as f32 * 0.4).collect();
            let gains = uniform_colour_tables(2, LN_2 * 0.3);
            let means = split_colour_means(width, height, 128.0, 10.0, -10.0);

            let ring_buf = gpu.upload_read_only(&ring_host).expect("upload ring");
            let half_values: Vec<half::f16> = ring_host
                .iter()
                .map(|&value| half::f16::from_f32(value))
                .collect();
            let search_ring_buf = gpu
                .upload_read_only(bytemuck::cast_slice::<half::f16, u8>(&half_values))
                .expect("upload f16 ring");
            let mv_buf = gpu.upload_read_only(&mv_host).expect("upload mv");
            let conf_buf = gpu.upload_read_only(&conf_host).expect("upload conf");
            let slots_buf = gpu.upload_read_only(&slots_host).expect("upload slots");
            let noise_buf = gpu.upload_read_only(&derived).expect("upload noise");
            let gains_buf = gpu.upload_read_only(&gains).expect("upload gains");
            let means_buf = gpu.upload_read_only(&means).expect("upload means");
            let map_buf = gpu.upload_read_only(&map_values).expect("upload noise map");
            let profile_buf = gpu.upload_read_only(&profile).expect("upload profile");
            let kaiser_buf = gpu.upload_read_only(&kaiser).expect("upload kaiser");
            let grain_buf = gpu.upload_read_only(&grain_table).expect("upload grain");

            let accum_scale = cross_frame_accum_scale(9, radius);
            let gf = grid_frames(radius);
            let zero_accum = vec![0i32; accum_len];
            let zero_wsum = vec![0i32; wsum_len];

            for &f16_search in search_types {
                for &variant in CollabVariant::ALL {
                    let fused_accum = gpu.upload(&zero_accum).expect("alloc fused accum");
                    let fused_wsum = gpu.upload(&zero_wsum).expect("alloc fused wsum");
                    let fused_weight = gpu.alloc(refs as u64 * WORD_BYTES).expect("alloc fused weight");

                    let fused_launch = CollabFusedLaunch {
                        ring: &ring_buf,
                        search_ring: f16_search.then_some(&search_ring_buf),
                        mv_field: &mv_buf,
                        confidence: &conf_buf,
                        neighbour_slots: &slots_buf,
                        noise: &noise_buf,
                        colour_gains: (channels == 2).then_some(&gains_buf),
                        colour_means: (channels == 2).then_some(&means_buf),
                        noise_map: (channels == 1).then_some(&map_buf),
                        dct_profile: &profile_buf,
                        kaiser: &kaiser_buf,
                        grain_autocov: (channels == 1).then_some(&grain_buf),
                        accum: &fused_accum,
                        wsum: &fused_wsum,
                        group_weight: &fused_weight,
                        centre_slot: radius,
                        c_min: 0.05,
                        lambda_ht: 2.7,
                        accum_scale,
                        colour_scale: 255.0,
                        colour_on: channels == 2,
                        pool_ratio: nl4d_pool_ratio(mode),
                        radius,
                        grid_frames: gf,
                        mv_stride,
                        conf_stride,
                        blk_step: 8,
                        blksize: 16,
                        blocks_x,
                        blocks_y,
                        width,
                        height,
                        channels,
                        spatial_radius: 9,
                        pooled: true,
                    };
                    gpu.run_collab_fused(&fused_launch, variant)
                        .expect("run collab_fused");

                    let members_bytes = (refs as u64) * u64::from(MEMBER_WORDS) * WORD_BYTES;
                    let members_buf = gpu.alloc(members_bytes).expect("alloc members");
                    let search_launch = CollabSearchLaunch {
                        ring: &ring_buf,
                        search_ring: f16_search.then_some(&search_ring_buf),
                        mv_field: &mv_buf,
                        confidence: &conf_buf,
                        neighbour_slots: &slots_buf,
                        grain_autocov: (channels == 1).then_some(&grain_buf),
                        members: &members_buf,
                        centre_slot: radius,
                        c_min: 0.05,
                        radius,
                        grid_frames: gf,
                        mv_stride,
                        conf_stride,
                        blk_step: 8,
                        blksize: 16,
                        blocks_x,
                        blocks_y,
                        width,
                        height,
                        channels,
                        spatial_radius: 9,
                    };
                    let search_variant = SearchVariant(CollabVariant { groups: 8, ..variant });
                    gpu.run_collab_search(&search_launch, search_variant)
                        .expect("run collab_search");

                    let split_accum = gpu.upload(&zero_accum).expect("alloc split accum");
                    let split_wsum = gpu.upload(&zero_wsum).expect("alloc split wsum");
                    let split_weight = gpu.alloc(refs as u64 * WORD_BYTES).expect("alloc split weight");
                    let filter_launch = CollabFilterLaunch {
                        ring: &ring_buf,
                        members: &members_buf,
                        neighbour_slots: &slots_buf,
                        noise: &noise_buf,
                        colour_gains: (channels == 2).then_some(&gains_buf),
                        colour_means: (channels == 2).then_some(&means_buf),
                        noise_map: (channels == 1).then_some(&map_buf),
                        dct_profile: &profile_buf,
                        kaiser: &kaiser_buf,
                        accum: &split_accum,
                        wsum: &split_wsum,
                        group_weight: &split_weight,
                        centre_slot: radius,
                        lambda_ht: 2.7,
                        accum_scale,
                        pool_ratio: nl4d_pool_ratio(mode),
                        colour_scale: 255.0,
                        colour_on: channels == 2,
                        grid_frames: gf,
                        width,
                        height,
                        channels,
                        pooled: true,
                    };
                    gpu.run_collab_filter(&filter_launch, variant.groups)
                        .expect("run collab_filter");

                    let got_accum = gpu.read::<i32>(&fused_accum).expect("read fused accum");
                    let want_accum = gpu.read::<i32>(&split_accum).expect("read split accum");
                    let got_wsum = gpu.read::<i32>(&fused_wsum).expect("read fused wsum");
                    let want_wsum = gpu.read::<i32>(&split_wsum).expect("read split wsum");
                    let got_weight = gpu.read::<f32>(&fused_weight).expect("read fused weight");
                    let want_weight = gpu.read::<f32>(&split_weight).expect("read split weight");

                    let tag = format!("c={channels} r={radius} f16={f16_search} var={}", variant.name());
                    assert_eq!(got_accum, want_accum, "accum mismatch on {tag}");
                    assert_eq!(got_wsum, want_wsum, "wsum mismatch on {tag}");
                    assert_same_bits(&tag, &want_weight, &got_weight);
                }
            }
        }
    }
}

#[test]
fn tiled_g16_chroma_f32_r16_returns_missing_variant_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (48u32, 40u32);
    let channels = 2u32;
    let frames = 3u32;
    let pixels = (width * height) as usize;
    let refs = ref_count(width, height);

    let ring_buf = gpu
        .alloc(pixels as u64 * u64::from(channels * frames) * WORD_BYTES)
        .unwrap();
    let mv_buf = gpu.alloc(16 * WORD_BYTES).unwrap();
    let conf_buf = gpu.alloc(8 * WORD_BYTES).unwrap();
    let slots_buf = gpu.upload_read_only(&[0u32, 2]).unwrap();
    let noise_buf = gpu.alloc(u64::from(DERIVED_WORDS) * WORD_BYTES).unwrap();
    let profile_buf = gpu.alloc(8 * WORD_BYTES).unwrap();
    let kaiser_buf = gpu.alloc(u64::from(PATCH_SIZE) * WORD_BYTES).unwrap();
    let accum_buf = gpu
        .alloc(pixels as u64 * u64::from(channels * frames) * WORD_BYTES)
        .unwrap();
    let wsum_buf = gpu.alloc(pixels as u64 * u64::from(frames) * WORD_BYTES).unwrap();
    let weight_buf = gpu.alloc(refs as u64 * WORD_BYTES).unwrap();

    let launch = CollabFusedLaunch {
        ring: &ring_buf,
        search_ring: None,
        mv_field: &mv_buf,
        confidence: &conf_buf,
        neighbour_slots: &slots_buf,
        noise: &noise_buf,
        colour_gains: None,
        colour_means: None,
        noise_map: None,
        dct_profile: &profile_buf,
        kaiser: &kaiser_buf,
        grain_autocov: None,
        accum: &accum_buf,
        wsum: &wsum_buf,
        group_weight: &weight_buf,
        centre_slot: 1,
        c_min: 0.05,
        lambda_ht: 2.7,
        accum_scale: ACCUM_SCALE,
        colour_scale: 0.0,
        colour_on: false,
        pool_ratio: 0.0,
        radius: 1,
        grid_frames: 2,
        mv_stride: 2,
        conf_stride: 1,
        blk_step: 8,
        blksize: 16,
        blocks_x: 1,
        blocks_y: 1,
        width,
        height,
        channels,
        spatial_radius: 16,
        pooled: false,
    };
    let variant = CollabVariant {
        groups: 16,
        walk: Walk::Clipped,
        centre: Centre::Tiled,
        batched: false,
    };

    let result = gpu.run_collab_fused(&launch, variant);
    assert!(
        matches!(result, Err(GpuError::MissingVariant { .. })),
        "expected MissingVariant, got {result:?}"
    );
}

/// Runs the scatter stage (`collab_fused` + `collab_normalise`) on rust-gpu for a single luma
/// frame with a Kaiser window of beta `kaiser_beta`.
fn run_scatter_stage_on_rust_gpu(
    frame: &[f32],
    width: u32,
    height: u32,
    sigma: f32,
    kaiser_beta: f32,
) -> (Vec<f32>, Vec<i32>) {
    let gpu = test_gpu_client();
    let pixels = (width * height) as usize;
    let refs = ref_count(width, height);
    let profile = dct_noise_profile(0.0);
    let kaiser = kaiser_window(kaiser_beta);
    let derived = derived_noise_words(sigma, &profile);
    let map_len = cell_map_len(width, height);
    let nan_map = vec![f32::NAN; map_len];

    let ring_buf = gpu.upload_read_only(frame).expect("upload frame");
    let mv_buf = gpu.upload_read_only(&[0i32; 4]).expect("upload mv");
    let conf_buf = gpu.upload_read_only(&[0.0f32; 2]).expect("upload conf");
    let slots_buf = gpu.upload_read_only(&[0u32; 2]).expect("upload slots");
    let noise_buf = gpu.upload_read_only(&derived).expect("upload noise");
    let map_buf = gpu.upload_read_only(&nan_map).expect("upload noise map");
    let profile_buf = gpu.upload_read_only(&profile).expect("upload profile");
    let kaiser_buf = gpu.upload_read_only(&kaiser).expect("upload kaiser");
    let accum_buf = gpu.upload(&vec![0i32; pixels]).expect("upload accum");
    let wsum_buf = gpu.upload(&vec![0i32; pixels]).expect("upload wsum");
    let weight_buf = gpu.alloc(refs as u64 * WORD_BYTES).expect("alloc weight");
    let output_buf = gpu.alloc(pixels as u64 * WORD_BYTES).expect("alloc output");

    let launch = CollabFusedLaunch {
        ring: &ring_buf,
        search_ring: None,
        mv_field: &mv_buf,
        confidence: &conf_buf,
        neighbour_slots: &slots_buf,
        noise: &noise_buf,
        colour_gains: None,
        colour_means: None,
        noise_map: Some(&map_buf),
        dct_profile: &profile_buf,
        kaiser: &kaiser_buf,
        grain_autocov: None,
        accum: &accum_buf,
        wsum: &wsum_buf,
        group_weight: &weight_buf,
        centre_slot: 0,
        c_min: 0.0,
        lambda_ht: 2.7,
        accum_scale: ACCUM_SCALE,
        colour_scale: 0.0,
        colour_on: false,
        pool_ratio: 0.0,
        radius: 1,
        grid_frames: grid_frames(1),
        mv_stride: 2,
        conf_stride: 1,
        blk_step: 8,
        blksize: 8,
        blocks_x: 1,
        blocks_y: 1,
        width,
        height,
        channels: 1,
        spatial_radius: 9,
        pooled: false,
    };
    gpu.run_collab_fused(&launch, CollabVariant::BASELINE)
        .expect("run collab_fused");

    let raw_wsum = gpu.read::<i32>(&wsum_buf).expect("read wsum");
    let weight_sum = expand_weight_map(&raw_wsum, width, height, &kaiser);

    let accumulators = CollabAccumulators {
        accum: &accum_buf,
        wsum: &wsum_buf,
    };
    let frame_desc = CollabFrame {
        width,
        height,
        channels: 1,
    };
    gpu.run_collab_normalise(&accumulators, &kaiser_buf, &output_buf, 0, frame_desc)
        .expect("run collab_normalise");

    let plane = gpu.read::<f32>(&output_buf).expect("read plane");
    (plane, weight_sum)
}

#[test]
fn scattering_every_member_at_zero_sigma_reproduces_the_input_on_rust_gpu() {
    let (width, height) = (48u32, 40u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.05);

    let (output, _) = run_scatter_stage_on_rust_gpu(&frame, width, height, 0.0, 0.0);

    for (idx, (&want, &have)) in frame.iter().zip(output.iter()).enumerate() {
        assert!(
            (want - have).abs() < 2e-3,
            "idx={idx}: want {want} got {have}, the scatter moved a pixel"
        );
    }
}

#[test]
fn every_member_reaches_the_weight_sum_not_only_the_reference_patch_on_rust_gpu() {
    let (width, height) = (64u32, 64u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.02);

    let (_, wsum) = run_scatter_stage_on_rust_gpu(&frame, width, height, 0.02, 0.0);

    let mut interior = Vec::new();
    for y in 16..height - 16 {
        for x in 16..width - 16 {
            interior.push(wsum[(y * width + x) as usize]);
        }
    }

    let smallest = *interior.iter().min().expect("interior is non-empty");
    assert!(smallest > 0, "every interior pixel must receive weight");

    let per_patch = interior
        .iter()
        .map(|&weight| weight as f64)
        .fold(f64::INFINITY, f64::min);
    let biggest = *interior.iter().max().expect("interior is non-empty") as f64;
    let spread = biggest / per_patch;
    assert!(
        spread > 9.0,
        "expected interior pixel to collect more than 9 reference patches, got {spread}"
    );
}

#[test]
fn the_aggregation_window_leaves_flat_content_flat_on_rust_gpu() {
    let (width, height) = (64u32, 64u32);
    let level = 0.5f32;
    let frame = vec![level; (width * height) as usize];

    let (plane, wsum) = run_scatter_stage_on_rust_gpu(&frame, width, height, 0.02, 2.0);

    for (idx, (&got, &weight)) in plane.iter().zip(wsum.iter()).enumerate() {
        assert!(weight > 0, "pixel {idx} collected no weight");
        assert!(
            (got - level).abs() < 1e-3,
            "pixel {idx} came back at {got}, expected {level}"
        );
    }
}

#[test]
fn the_aggregation_window_reweights_the_blend_on_rust_gpu() {
    let (width, height) = (64u32, 64u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.05);

    let (uniform, _) = run_scatter_stage_on_rust_gpu(&frame, width, height, 0.02, 0.0);
    let (windowed, _) = run_scatter_stage_on_rust_gpu(&frame, width, height, 0.02, 2.0);

    let moved = uniform
        .iter()
        .zip(windowed.iter())
        .filter(|(u, w)| (*u - *w).abs() > 1e-4)
        .count();
    assert!(
        moved > uniform.len() / 100,
        "expected taper to move >1% of pixels, moved {moved} of {}",
        uniform.len()
    );
}

pub(super) fn derived_noise_words(sigma: f32, profile: &[f32; 8]) -> Vec<f32> {
    let scale = weight_scale(sigma, profile);
    let values = DerivedValues {
        sigma: [sigma, sigma],
        weight_scale: scale,
        ..DerivedValues::default()
    };
    values.to_words().to_vec()
}

pub(super) fn synthetic_ring(width: u32, height: u32, channels: u32, frames: u32) -> Vec<f32> {
    let pixels = (width * height) as usize;
    let mut ring = Vec::with_capacity(frames as usize * pixels * channels as usize);

    for slot in 0..frames {
        for y in 0..height {
            for x in 0..width {
                for ch in 0..channels {
                    let base_x = (x + slot) % width;
                    let base_y = (y + slot / 2) % height;
                    let u = base_x as f32 / width as f32;
                    let v = base_y as f32 / height as f32;
                    let t1 = (base_x as f32 * 0.31 + base_y as f32 * 0.17).sin() * 0.18;
                    let t2 = (base_x as f32 * 0.53 - base_y as f32 * 0.37).cos() * 0.12;
                    let grad = 0.40 + u * 0.20 + v * 0.15 + t1 + t2;
                    let seed = ((slot * 131 + y) * 1009 + x) * 17 + ch * 7;
                    let noise = (hash_unit(seed) - 0.5) * 0.08;
                    ring.push(grad + noise);
                }
            }
        }
    }

    let _ = GRAIN_AUTOCOV_WORDS;
    ring
}

fn hash_unit(seed: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    x = x.wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;

    (x & 0x00FF_FFFF) as f32 / 16_777_216.0
}
