use super::behaviour::{FusedSetup, run_fused_setup, unique_unit_frame};
use crate::collab::geometry::ref_count;
use crate::collab::gpu::aggregate::{CollabAccumulators, CollabFrame};
use crate::collab::gpu::fused::CollabFusedLaunch;
use crate::collab::grid_frames;
use crate::collab::kernels::aggregate::{ACCUM_SCALE, kaiser_window, weight_scale};
use crate::collab::kernels::fused::CollabVariant;
use crate::collab::kernels::transforms::dct_noise_profile;
use crate::collab::tests::helpers::noisy_flat_field;
use crate::gpu::WORD_BYTES;
use crate::noise::DerivedValues;
use crate::testing::test_gpu_client;

#[test]
fn cross_frame_planted_match_scatters_into_neighbour_slot_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (40u32, 32u32);
    let frame = unique_unit_frame(width, height);
    let mut ring = Vec::with_capacity(frame.len() * 3);
    for _ in 0..3 {
        ring.extend_from_slice(&frame);
    }

    let blocks_x = width.div_ceil(4);
    let blocks_y = height.div_ceil(4);
    let conf_stride = blocks_x * blocks_y;
    let mv_stride = conf_stride * 2;

    let mut setup = FusedSetup::centre_only(vec![0.0; frame.len()], width, height);
    setup.ring = ring;
    setup.mv_field = vec![0i32; (2 * mv_stride) as usize];
    setup.confidence = vec![1.0f32; (2 * conf_stride) as usize];
    setup.neighbour_slots = vec![0, 2];
    setup.centre_slot = 1;
    setup.radius = 1;
    setup.mv_stride = mv_stride;
    setup.conf_stride = conf_stride;
    setup.blocks_x = blocks_x;
    setup.blocks_y = blocks_y;
    setup.c_min = 0.05;

    let got = run_fused_setup(&gpu, &setup, CollabVariant::BASELINE);
    assert!(got.frame_weight_sum(1) > 0, "centre slot must receive weight");
    assert!(
        got.frame_weight_sum(0) > 0 || got.frame_weight_sum(2) > 0,
        "at least one confident neighbour slot must receive scatter"
    );
}

#[test]
fn direct_zero_fused_normalise_pipeline_suppresses_noise_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (64u32, 48u32);
    let pixels = (width * height) as usize;
    let refs = ref_count(width, height);
    let frame = noisy_flat_field(width, height, 0.5, 0.04);

    let profile = dct_noise_profile(0.0);
    let kaiser = kaiser_window(2.0);
    let scale = weight_scale(0.04, &profile);
    let derived = DerivedValues {
        sigma: [0.04, 0.04],
        weight_scale: scale,
        ..DerivedValues::default()
    };
    let noise_words = derived.to_words();

    let ring_buf = gpu.upload_read_only(&frame).expect("upload ring");
    let mv_buf = gpu.upload_read_only(&[0i32; 4]).expect("upload mv");
    let conf_buf = gpu.upload_read_only(&[0.0f32; 2]).expect("upload conf");
    let slots_buf = gpu.upload_read_only(&[0u32; 2]).expect("upload slots");
    let noise_buf = gpu.upload_read_only(&noise_words).expect("upload noise");
    let profile_buf = gpu.upload_read_only(&profile).expect("upload profile");
    let kaiser_buf = gpu.upload_read_only(&kaiser).expect("upload kaiser");
    let accum_buf = gpu.alloc(pixels as u64 * WORD_BYTES).expect("alloc accum");
    let wsum_buf = gpu.alloc(pixels as u64 * WORD_BYTES).expect("alloc wsum");
    let weight_buf = gpu.alloc(refs as u64 * WORD_BYTES).expect("alloc weight");
    let output_buf = gpu.alloc(pixels as u64 * WORD_BYTES).expect("alloc output");

    let accumulators = CollabAccumulators {
        accum: &accum_buf,
        wsum: &wsum_buf,
    };
    let frame_desc = CollabFrame {
        width,
        height,
        channels: 1,
    };

    gpu.run_collab_zero_accum(&accumulators, 0, pixels as u32, 1)
        .expect("run collab_zero_accum");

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
        centre_slot: 0,
        c_min: 0.05,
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

    gpu.run_collab_normalise(&accumulators, &kaiser_buf, &output_buf, 0, frame_desc)
        .expect("run collab_normalise");

    let output = gpu.read::<f32>(&output_buf).expect("read denoised output");
    let in_var: f64 = frame.iter().map(|&v| ((v - 0.5) as f64).powi(2)).sum::<f64>() / pixels as f64;
    let out_var: f64 = output.iter().map(|&v| ((v - 0.5) as f64).powi(2)).sum::<f64>() / pixels as f64;
    assert!(
        out_var < in_var * 0.25,
        "direct zero->fused->normalise pipeline must suppress noise: in={in_var}, out={out_var}"
    );
}
