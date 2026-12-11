use crate::bench_api::grain_autocov::decaying_grain_table;
use crate::collab::geometry::{cell_map_len, ref_count};
use crate::collab::gpu::fused::CollabFusedLaunch;
use crate::collab::grid_frames;
use crate::collab::kernels::aggregate::{
    WEIGHT_GAIN,
    cross_frame_accum_scale,
    expand_weight_map,
    kaiser_window,
    weight_scale,
};
use crate::collab::kernels::fused::{Centre, CollabVariant, Walk};
use crate::collab::kernels::transforms::dct_noise_profile;
use crate::collab::tests::helpers::{make_unique_frame, noisy_flat_field};
use crate::gpu::parity::assert_same_bits;
use crate::gpu::{GpuClient, WORD_BYTES};
use crate::nlmeans::ChannelMode;
use crate::noise::{DerivedValues, SPECTRUM_FACTORS};
use crate::testing::test_gpu_client;

/// Inputs for a single rust-gpu `collab_fused` behaviour test.
pub(super) struct FusedSetup {
    /// Interleaved frame ring samples.
    pub(super) ring: Vec<f32>,
    /// Motion vectors across all neighbours.
    pub(super) mv_field: Vec<i32>,
    /// Motion confidences across all neighbours.
    pub(super) confidence: Vec<f32>,
    /// Ring slot index of each temporal neighbour.
    pub(super) neighbour_slots: Vec<u32>,
    /// Ring slot holding the centre frame.
    pub(super) centre_slot: u32,
    /// Minimum motion-block confidence for temporal members.
    pub(super) c_min: f32,
    /// Temporal radius in frames.
    pub(super) radius: u32,
    /// Centre search half-width in pixels.
    pub(super) spatial_radius: u32,
    /// Words between consecutive neighbours in `mv_field`.
    pub(super) mv_stride: u32,
    /// Words between consecutive neighbours in `confidence`.
    pub(super) conf_stride: u32,
    /// Motion blocks across the frame.
    pub(super) blocks_x: u32,
    /// Motion blocks down the frame.
    pub(super) blocks_y: u32,
    /// Frame width in pixels.
    pub(super) width: u32,
    /// Frame height in pixels.
    pub(super) height: u32,
    /// Per-channel noise sigmas.
    pub(super) channel_sigmas: Vec<f32>,
    /// Hard threshold multiplier.
    pub(super) lambda_ht: f32,
    /// Residual correlation parameter for the DCT profile.
    pub(super) rho: f32,
    /// Optional explicit DCT profile override.
    pub(super) profile_override: Option<[f32; 8]>,
    /// Kaiser window beta.
    pub(super) kaiser_beta: f32,
    /// Optional pooled threshold ratio.
    pub(super) pooled: Option<f32>,
    /// Channel mode.
    pub(super) channel_mode: ChannelMode,
    /// Optional chroma colour gain tables.
    pub(super) colour_gains: Option<Vec<f32>>,
    /// Optional chroma colour means.
    pub(super) colour_means: Option<Vec<f32>>,
    /// Colour scale factor.
    pub(super) colour_scale: f32,
    /// Optional luma spectrum band factors.
    pub(super) spectrum: Option<[f32; SPECTRUM_FACTORS as usize]>,
    /// Optional luma flat cut.
    pub(super) flat_cut: Option<f32>,
    /// Optional luma cell map values.
    pub(super) cell_map: Option<Vec<f32>>,
    /// Sigma scale for the cell map.
    pub(super) sigma_scale: f32,
    /// Optional luma grain autocovariance table.
    pub(super) grain_autocov: Option<Vec<f32>>,
}

impl FusedSetup {
    pub(super) fn centre_only(frame: Vec<f32>, width: u32, height: u32) -> Self {
        Self {
            ring: frame,
            mv_field: vec![0i32; 4],
            confidence: vec![f32::NEG_INFINITY; 2],
            neighbour_slots: vec![0u32, 0u32],
            centre_slot: 0,
            c_min: 0.0,
            radius: 1,
            spatial_radius: 4,
            mv_stride: 2,
            conf_stride: 1,
            blocks_x: 1,
            blocks_y: 1,
            width,
            height,
            channel_sigmas: vec![0.02],
            lambda_ht: 5.3,
            rho: 0.0,
            profile_override: None,
            kaiser_beta: 0.0,
            pooled: None,
            channel_mode: ChannelMode::Luma,
            colour_gains: None,
            colour_means: None,
            colour_scale: 0.0,
            spectrum: None,
            flat_cut: None,
            cell_map: None,
            sigma_scale: 0.0,
            grain_autocov: None,
        }
    }

    pub(super) fn frames(&self) -> u32 {
        let frame_len = self.width * self.height * self.channel_mode.count();
        self.ring.len() as u32 / frame_len
    }
}

/// Aggregated output of one rust-gpu `collab_fused` launch.
pub(super) struct FusedAggregated {
    /// Raw fixed-point accumulators.
    pub(super) accum: Vec<i32>,
    /// Expanded per-pixel weight sum.
    pub(super) wsum: Vec<i32>,
    /// Inverse-variance group weights.
    pub(super) group_weight: Vec<f32>,
    /// Pixels per frame.
    pub(super) pixels: usize,
}

impl FusedAggregated {
    pub(super) fn pixel(&self, idx: usize) -> f64 {
        let weight_sum = self.wsum[idx];
        if weight_sum == 0 {
            0.0
        } else {
            self.accum[idx] as f64 * WEIGHT_GAIN as f64 / weight_sum as f64
        }
    }

    pub(super) fn frame_weight_sum(&self, slot: usize) -> i64 {
        self.wsum[slot * self.pixels..(slot + 1) * self.pixels]
            .iter()
            .map(|&weight| weight as i64)
            .sum()
    }
}

/// Runs `collab_fused` on `gpu` for `setup` and `variant`.
pub(super) fn run_fused_setup(
    gpu: &GpuClient,
    setup: &FusedSetup,
    variant: CollabVariant,
) -> FusedAggregated {
    let channels = setup.channel_mode.count();
    let pixels = (setup.width * setup.height) as usize;
    let frames = setup.frames() as usize;
    let refs = ref_count(setup.width, setup.height);
    let accum_len = pixels * channels as usize * frames;
    let wsum_len = pixels * frames;

    let profile = setup
        .profile_override
        .unwrap_or_else(|| dct_noise_profile(setup.rho));
    let kaiser = kaiser_window(setup.kaiser_beta);

    let mut derived = DerivedValues::default();
    derived.sigma[0] = setup.channel_sigmas[0];
    derived.sigma[1] = if setup.channel_sigmas.len() > 1 {
        setup.channel_sigmas[1]
    } else {
        setup.channel_sigmas[0]
    };
    derived.weight_scale = weight_scale(setup.channel_sigmas[0], &profile);
    derived.sigma_scale = setup.sigma_scale;
    if let Some(spectrum) = setup.spectrum {
        derived.spectrum = spectrum;
    }
    if let Some(flat_cut) = setup.flat_cut {
        derived.flat_cut = flat_cut;
    }
    let noise_words = derived.to_words();

    let map_len = cell_map_len(setup.width, setup.height);
    let nan_map = vec![f32::NAN; map_len];
    let map_slice = setup.cell_map.as_deref().unwrap_or(&nan_map);

    let ring_buf = gpu.upload_read_only(&setup.ring).expect("upload ring");
    let mv_buf = gpu.upload_read_only(&setup.mv_field).expect("upload mv");
    let conf_buf = gpu.upload_read_only(&setup.confidence).expect("upload conf");
    let slots_buf = gpu
        .upload_read_only(&setup.neighbour_slots)
        .expect("upload slots");
    let noise_buf = gpu.upload_read_only(&noise_words).expect("upload noise");
    let gains_buf = setup
        .colour_gains
        .as_deref()
        .map(|data| gpu.upload_read_only(data).expect("upload gains"));
    let means_buf = setup
        .colour_means
        .as_deref()
        .map(|data| gpu.upload_read_only(data).expect("upload means"));
    let map_buf = gpu.upload_read_only(map_slice).expect("upload cell map");
    let profile_buf = gpu.upload_read_only(&profile).expect("upload profile");
    let kaiser_buf = gpu.upload_read_only(&kaiser).expect("upload kaiser");
    let grain_buf = setup
        .grain_autocov
        .as_deref()
        .map(|data| gpu.upload_read_only(data).expect("upload grain"));

    let accum_buf = gpu.upload(&vec![0i32; accum_len]).expect("upload zero accum");
    let wsum_buf = gpu.upload(&vec![0i32; wsum_len]).expect("upload zero wsum");
    let weight_buf = gpu.alloc(refs as u64 * WORD_BYTES).expect("alloc weight");

    let accum_scale = cross_frame_accum_scale(setup.spatial_radius, setup.radius);
    let launch = CollabFusedLaunch {
        ring: &ring_buf,
        search_ring: None,
        mv_field: &mv_buf,
        confidence: &conf_buf,
        neighbour_slots: &slots_buf,
        noise: &noise_buf,
        colour_gains: gains_buf.as_ref(),
        colour_means: means_buf.as_ref(),
        noise_map: Some(&map_buf),
        dct_profile: &profile_buf,
        kaiser: &kaiser_buf,
        grain_autocov: grain_buf.as_ref(),
        accum: &accum_buf,
        wsum: &wsum_buf,
        group_weight: &weight_buf,
        centre_slot: setup.centre_slot,
        c_min: setup.c_min,
        lambda_ht: setup.lambda_ht,
        accum_scale,
        colour_scale: setup.colour_scale,
        colour_on: setup.colour_gains.is_some(),
        pool_ratio: setup.pooled.unwrap_or(0.0),
        radius: setup.radius,
        grid_frames: grid_frames(setup.radius),
        mv_stride: setup.mv_stride,
        conf_stride: setup.conf_stride,
        blk_step: 4,
        blksize: 8,
        blocks_x: setup.blocks_x,
        blocks_y: setup.blocks_y,
        width: setup.width,
        height: setup.height,
        channels,
        spatial_radius: setup.spatial_radius,
        pooled: setup.pooled.is_some(),
    };
    gpu.run_collab_fused(&launch, variant).expect("run collab_fused");

    let accum = gpu.read::<i32>(&accum_buf).expect("read accum");
    let raw_wsum = gpu.read::<i32>(&wsum_buf).expect("read wsum");
    let group_weight = gpu.read::<f32>(&weight_buf).expect("read group_weight");

    let mut expanded_wsum = Vec::with_capacity(wsum_len);
    for slot in 0..frames {
        let slice = &raw_wsum[slot * pixels..(slot + 1) * pixels];
        expanded_wsum.extend(expand_weight_map(slice, setup.width, setup.height, &kaiser));
    }

    FusedAggregated {
        accum,
        wsum: expanded_wsum,
        group_weight,
        pixels,
    }
}

pub(super) fn unique_unit_frame(width: u32, height: u32) -> Vec<f32> {
    let raw = make_unique_frame(width, height);
    let peak = raw.iter().copied().fold(0.0f32, f32::max);
    raw.into_iter().map(|value| value / peak).collect()
}

#[test]
fn zero_sigma_hands_every_member_back_unchanged_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (32u32, 24u32);
    let frame = unique_unit_frame(width, height);
    let mut setup = FusedSetup::centre_only(frame.clone(), width, height);
    setup.channel_sigmas = vec![0.0];

    let got = run_fused_setup(&gpu, &setup, CollabVariant::BASELINE);
    for (idx, &want) in frame.iter().enumerate() {
        let have = got.pixel(idx) as f32;
        assert!((want - have).abs() < 2e-3, "idx={idx}: want {want} got {have}");
    }
}

#[test]
fn group_size_rounds_down_to_a_power_of_two_on_rust_gpu() {
    let gpu = test_gpu_client();
    // 8x8 frame has only 1 valid patch position (k_use = 1); 10x8 has 3 (k_use = 2); 11x9 has 8 (k_use = 4).
    for &(width, height) in &[(8u32, 8u32), (10, 8), (11, 9)] {
        let frame = noisy_flat_field(width, height, 0.5, 0.02);
        let setup = FusedSetup::centre_only(frame, width, height);
        let got = run_fused_setup(&gpu, &setup, CollabVariant::BASELINE);
        for &weight in &got.group_weight {
            assert!(
                weight.is_finite() && weight > 0.0,
                "{width}x{height} bad weight {weight}"
            );
        }
    }
}

#[test]
fn noise_is_suppressed_on_a_flat_field_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (64u32, 64u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.03);
    let mut setup = FusedSetup::centre_only(frame.clone(), width, height);
    setup.spatial_radius = 9;
    setup.channel_sigmas = vec![0.03];
    setup.lambda_ht = 2.7;

    let got = run_fused_setup(&gpu, &setup, CollabVariant::BASELINE);
    let in_var: f64 = frame.iter().map(|&v| ((v - 0.5) as f64).powi(2)).sum::<f64>() / frame.len() as f64;
    let out_var: f64 = (0..frame.len())
        .map(|i| (got.pixel(i) - 0.5).powi(2))
        .sum::<f64>()
        / frame.len() as f64;
    assert!(
        out_var < in_var * 0.2,
        "expected strong noise suppression: in_var={in_var}, out_var={out_var}"
    );
}

#[test]
fn pooling_changes_the_output_and_walks_agree_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (41u32, 23u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.03);
    let plain_setup = FusedSetup::centre_only(frame.clone(), width, height);
    let mut pooled_setup = FusedSetup::centre_only(frame, width, height);
    pooled_setup.pooled = Some(1.2);

    let plain = run_fused_setup(&gpu, &plain_setup, CollabVariant::BASELINE);
    let clipped = run_fused_setup(&gpu, &pooled_setup, CollabVariant::BASELINE);
    let uniform_variant = CollabVariant {
        walk: Walk::Uniform,
        ..CollabVariant::BASELINE
    };
    let uniform = run_fused_setup(&gpu, &pooled_setup, uniform_variant);

    assert_ne!(plain.accum, clipped.accum, "pooling should change the output");
    assert_eq!(
        clipped.accum, uniform.accum,
        "clipped and uniform walks must agree"
    );
    assert_eq!(clipped.wsum, uniform.wsum);
    assert_same_bits(
        "pooled walk group_weight",
        &clipped.group_weight,
        &uniform.group_weight,
    );
}

#[test]
fn cell_map_scales_luma_threshold_and_nan_changes_nothing_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (36u32, 28u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.03);
    let mut base = FusedSetup::centre_only(frame.clone(), width, height);
    base.channel_sigmas = vec![0.03];
    base.lambda_ht = 2.7;

    let plain = run_fused_setup(&gpu, &base, CollabVariant::BASELINE);

    let map_len = cell_map_len(width, height);
    let mut nan_setup = FusedSetup::centre_only(frame.clone(), width, height);
    nan_setup.channel_sigmas = vec![0.03];
    nan_setup.lambda_ht = 2.7;
    nan_setup.cell_map = Some(vec![f32::NAN; map_len]);
    nan_setup.sigma_scale = 1.0;
    let nan_out = run_fused_setup(&gpu, &nan_setup, CollabVariant::BASELINE);
    assert_eq!(plain.accum, nan_out.accum, "all-NaN cell map must change nothing");

    let mut scaled_setup = FusedSetup::centre_only(frame, width, height);
    scaled_setup.channel_sigmas = vec![0.03];
    scaled_setup.lambda_ht = 2.7;
    scaled_setup.cell_map = Some(vec![0.06 * 255.0; map_len]);
    scaled_setup.sigma_scale = 1.0;
    let scaled_out = run_fused_setup(&gpu, &scaled_setup, CollabVariant::BASELINE);
    assert_ne!(
        plain.accum, scaled_out.accum,
        "constant cell map must scale luma threshold"
    );
}

#[test]
fn grain_matching_changes_luma_and_all_variants_agree_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (41u32, 23u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.04);

    let base = FusedSetup::centre_only(frame.clone(), width, height);
    let mut grain_setup = FusedSetup::centre_only(frame, width, height);
    grain_setup.grain_autocov = Some(decaying_grain_table(0.08));

    let without_grain = run_fused_setup(&gpu, &base, CollabVariant::BASELINE);
    let with_grain = run_fused_setup(&gpu, &grain_setup, CollabVariant::BASELINE);
    assert_ne!(
        without_grain.accum, with_grain.accum,
        "grain matching must alter candidate ranking on noisy luma"
    );

    let sliding = CollabVariant {
        centre: Centre::Sliding,
        walk: Walk::Uniform,
        ..CollabVariant::BASELINE
    };
    let with_grain_sliding = run_fused_setup(&gpu, &grain_setup, sliding);
    assert_eq!(with_grain.accum, with_grain_sliding.accum);
    assert_eq!(with_grain.wsum, with_grain_sliding.wsum);
}

#[test]
fn gated_neighbour_receives_no_scatter_on_rust_gpu() {
    let gpu = test_gpu_client();
    let (width, height) = (32u32, 24u32);
    let frame = unique_unit_frame(width, height);
    let mut ring = Vec::with_capacity(frame.len() * 3);
    for _ in 0..3 {
        ring.extend_from_slice(&frame);
    }

    let mut setup = FusedSetup::centre_only(vec![0.0; frame.len()], width, height);
    setup.ring = ring;
    setup.neighbour_slots = vec![0, 2];
    setup.centre_slot = 1;
    setup.c_min = 0.5;
    setup.confidence = vec![0.1, 0.9];

    let got = run_fused_setup(&gpu, &setup, CollabVariant::BASELINE);
    assert_eq!(
        got.frame_weight_sum(0),
        0,
        "gated neighbour 0 must get zero scatter"
    );
    assert!(got.frame_weight_sum(1) > 0, "centre frame must get scatter");
}
