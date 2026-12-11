use super::fixtures::{H2_INV_NORM, NOISE_OFFSET, RING_FRAMES, WindowSpec, hashed_ring, hashed_unit};
use crate::gpu::{GpuBuffer, GpuClient, WORD_BYTES};
use crate::nlmeans::ChannelMode;
use crate::nlmeans::gpu::buckets::{WindowBucket, window_shared_words};
use crate::nlmeans::gpu::window::WindowRadii;
use crate::nlmeans::gpu::{AccumBuffers, NlmGeometry};
use crate::noise::{DERIVED_H2_INV_NORM, DERIVED_NOISE_OFFSET, DERIVED_PILOT_H2_INV_NORM, DERIVED_WORDS};
use crate::testing::test_gpu_client;
use crate::tune::sites::{
    AccumulateCandidate,
    GpuAccumulateSite,
    GpuConfidenceBinding,
    GpuWindowPass,
    GpuWindowSite,
    WindowCandidate,
};
use crate::tune::{Fidelity, GpuVariantSite, PlaneDiff, SiteCandidate, compare_gpu_outputs, diff_plane};

fn upload_derived(client: &GpuClient, h2_field: u32, h2_inv_norm: f32, offset: f32) -> GpuBuffer {
    let mut words = vec![0.0_f32; DERIVED_WORDS as usize];
    words[h2_field as usize] = h2_inv_norm;
    words[DERIVED_NOISE_OFFSET as usize] = offset;
    client.upload_read_only(&words).expect("upload derived")
}

fn gpu_window_site(client: &GpuClient, spec: &WindowSpec) -> GpuWindowSite {
    let channels = spec.channels.count();
    let geometry = NlmGeometry {
        width: spec.width,
        height: spec.height,
        channels,
    };
    let radii = WindowRadii {
        patch_radius: spec.patch_radius,
        search_radius: spec.search_radius,
    };
    let ring = hashed_ring(spec.width, spec.height, channels, RING_FRAMES, 11);
    let input = client.upload_read_only(&ring).expect("upload ring");
    let reference = if spec.reference {
        let ref_ring = hashed_ring(spec.width, spec.height, channels, RING_FRAMES, 29);
        let buffer = client.upload_read_only(&ref_ring).expect("upload reference");
        Some(buffer)
    } else {
        None
    };

    let h2_field = if spec.pilot {
        DERIVED_PILOT_H2_INV_NORM
    } else {
        DERIVED_H2_INV_NORM
    };
    let noise = upload_derived(client, h2_field, H2_INV_NORM, NOISE_OFFSET);
    let outputs = AccumBuffers::alloc(client, geometry).expect("alloc accum");

    let pass = if spec.pair {
        let confidence = if spec.confidence {
            let step = 8_u32;
            let blocks_x = spec.width.div_ceil(step);
            let blocks_y = spec.height.div_ceil(step);
            let count = (blocks_x * blocks_y) as usize;
            let fwd_data: Vec<f32> = (0..count).map(|index| hashed_unit(index as u32, 41)).collect();
            let bwd_data: Vec<f32> = (0..count).map(|index| hashed_unit(index as u32, 43)).collect();
            let forward = client.upload_read_only(&fwd_data).expect("upload fwd conf");
            let backward = client.upload_read_only(&bwd_data).expect("upload bwd conf");
            let bytes = count as u64 * WORD_BYTES;
            Some(GpuConfidenceBinding {
                forward,
                forward_offset: 0,
                backward,
                backward_offset: 0,
                bytes,
                step,
                blocks_x,
                blocks_y,
            })
        } else {
            None
        };

        GpuWindowPass::Pair {
            frame_fwd: 0,
            frame_bwd: 2,
            confidence,
        }
    } else {
        let side = 2 * spec.search_radius + 1;
        let offsets_len = (side * side) as usize;
        let offsets_data: Vec<f32> = (0..offsets_len).map(|index| 0.25 * (index % 5) as f32).collect();
        let offsets = client.upload_read_only(&offsets_data).expect("upload offsets");
        GpuWindowPass::Single { offsets }
    };

    GpuWindowSite::new(
        client.clone(),
        pass,
        input,
        reference,
        outputs,
        1,
        noise,
        h2_field,
        geometry,
        radii,
    )
    .expect("valid window radii")
}

fn gpu_accumulate_site(
    client: &GpuClient,
    width: u32,
    height: u32,
    channels: ChannelMode,
    q_x: i32,
    q_y: i32,
) -> GpuAccumulateSite {
    let geometry = NlmGeometry {
        width,
        height,
        channels: channels.count(),
    };
    let ring = hashed_ring(width, height, geometry.channels, RING_FRAMES, 7);
    let input = client.upload_read_only(&ring).expect("upload ring");
    let pixels = (width * height) as usize;
    let weights_data: Vec<f32> = (0..pixels).map(|index| hashed_unit(index as u32, 19)).collect();
    let weights = client.upload_read_only(&weights_data).expect("upload weights");
    let outputs = AccumBuffers::alloc(client, geometry).expect("alloc accum");

    GpuAccumulateSite {
        client: client.clone(),
        input,
        weights,
        outputs,
        frame: 1,
        q_x,
        q_y,
        geometry,
    }
}

fn assert_gpu_candidates_match_baseline<S: GpuVariantSite>(site: &S, label: &str) -> S::Outputs {
    let baseline = site.baseline();
    let baseline_outputs = site.scratch_outputs().expect("baseline scratch");
    site.launch(baseline, &baseline_outputs).expect("baseline launch");

    let candidate_outputs = site.scratch_outputs().expect("candidate scratch");
    for &candidate in S::Candidate::ALL {
        if candidate == baseline {
            continue;
        }

        site.clear_outputs(&candidate_outputs).expect("clear outputs");
        site.launch(candidate, &candidate_outputs)
            .expect("candidate launch");

        let fidelity = candidate.fidelity();
        let verdict = compare_gpu_outputs(site, &baseline_outputs, &candidate_outputs, fidelity)
            .expect("compare outputs");
        let name = candidate.name();
        assert!(verdict.passed(), "{label} {name}: {verdict:?}");
    }

    baseline_outputs
}

#[test]
fn gpu_accumulate_uses_no_shared_memory_and_keys_on_its_lanes() {
    let client = test_gpu_client();
    let site = gpu_accumulate_site(&client, 640, 360, ChannelMode::Chroma, 1, -1);

    let key = site.key();

    assert_eq!(site.shared_bytes(AccumulateCandidate::Thin32x16), 0);
    assert_eq!(key.as_str(), "nlm_accumulate|w1024|h512|ch=2");
}

#[test]
fn every_gpu_accumulate_shape_matches_the_baseline_bit_for_bit() {
    let client = test_gpu_client();

    for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
        for (width, height) in [(70_u32, 45_u32), (33, 17)] {
            for (q_x, q_y) in [(1, 0), (-3, 2), (4, -4)] {
                let site = gpu_accumulate_site(&client, width, height, channels, q_x, q_y);
                let label = format!("{channels:?} {width}x{height} ({q_x}, {q_y})");
                let baseline = assert_gpu_candidates_match_baseline(&site, &label);

                let weights: Vec<f32> = client.read(&baseline.weight_sum).expect("read weights");
                let has_signal = weights.iter().any(|&weight| weight > 0.0);
                assert!(has_signal, "{label}: the baseline accumulated nothing");
            }
        }
    }
}

#[test]
fn gpu_window_shared_bytes_match_bucket_words() {
    let client = test_gpu_client();
    let mut pair = WindowSpec::pair(64, 48, ChannelMode::Chroma);
    pair.patch_radius = 3;
    pair.search_radius = 7;
    let mut single = pair;
    single.pair = false;

    let pair_site = gpu_window_site(&client, &pair);
    let single_site = gpu_window_site(&client, &single);
    let bucket = WindowBucket::for_radii(3, 7).expect("bucket");

    for &candidate in WindowCandidate::ALL {
        let expected_pair = window_shared_words(bucket, candidate, 2, true) as usize * WORD_BYTES as usize;
        let expected_single = window_shared_words(bucket, candidate, 2, false) as usize * WORD_BYTES as usize;

        assert_eq!(pair_site.shared_bytes(candidate), expected_pair);
        assert_eq!(single_site.shared_bytes(candidate), expected_single);
    }
}

#[test]
fn gpu_window_keys_name_the_kernel_and_every_compiled_value() {
    let client = test_gpu_client();
    let mut spec = WindowSpec::pair(1920, 1080, ChannelMode::Chroma);
    spec.reference = true;
    spec.confidence = true;
    let site = gpu_window_site(&client, &spec);

    let key = site.key();

    assert_eq!(
        key.as_str(),
        "nlm_window|w2048|h2048|kernel=pair|ref=1|conf=1|step=8|ch=2|pr=2|sr=3"
    );
}

#[test]
fn every_gpu_window_candidate_matches_the_baseline_within_its_fidelity() {
    let client = test_gpu_client();
    let mut specs = Vec::new();

    for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
        for (width, height) in [(70_u32, 45_u32), (33, 17)] {
            for pair in [false, true] {
                for reference in [false, true] {
                    let mut spec = WindowSpec::single(width, height, channels);
                    spec.pair = pair;
                    spec.reference = reference;
                    spec.confidence = pair && width == 70;
                    specs.push(spec);
                }
            }
        }
    }

    for spec in specs {
        let site = gpu_window_site(&client, &spec);
        let label = format!("{spec:?}");
        let baseline = assert_gpu_candidates_match_baseline(&site, &label);

        let weights: Vec<f32> = client.read(&baseline.weight_sum).expect("read weights");
        let has_signal = weights.iter().any(|&weight| weight > 0.0);
        assert!(has_signal, "{label}: the baseline accumulated nothing");
    }
}

fn edited_gpu_accum(
    client: &GpuClient,
    outputs: &AccumBuffers,
    change: impl Fn(&mut [f32], &mut [f32], &mut [f32]),
) -> AccumBuffers {
    let mut accum: Vec<f32> = client.read(&outputs.accum).expect("read accum");
    let mut weight_sum: Vec<f32> = client.read(&outputs.weight_sum).expect("read weights");
    let mut max_weight: Vec<f32> = client.read(&outputs.max_weight).expect("read max");
    change(&mut accum, &mut weight_sum, &mut max_weight);

    let accum_buf = client.upload(&accum).expect("upload accum");
    let weight_buf = client.upload(&weight_sum).expect("upload weights");
    let max_buf = client.upload(&max_weight).expect("upload max");

    AccumBuffers {
        accum: accum_buf,
        weight_sum: weight_buf,
        max_weight: max_buf,
    }
}

#[test]
fn the_gpu_separable_check_compares_normalised_estimates_not_raw_sums() {
    let client = test_gpu_client();
    let spec = WindowSpec::pair(70, 45, ChannelMode::Chroma);
    let site = gpu_window_site(&client, &spec);
    let baseline = site.scratch_outputs().expect("scratch");
    site.launch(WindowCandidate::Block32x8, &baseline)
        .expect("launch");

    let bound = WindowCandidate::Separable32x8.fidelity();
    let scaled = edited_gpu_accum(&client, &baseline, |accum, weight_sum, max_weight| {
        let all_values = accum
            .iter_mut()
            .chain(weight_sum.iter_mut())
            .chain(max_weight.iter_mut());
        for value in all_values {
            *value *= 1.01;
        }
    });

    let base_accum: Vec<f32> = client.read(&baseline.accum).expect("read base accum");
    let scaled_accum: Vec<f32> = client.read(&scaled.accum).expect("read scaled accum");
    let raw_diff = diff_plane(&base_accum, &scaled_accum);
    let raw_verdict = bound.judge(&[raw_diff]);

    let normalised = compare_gpu_outputs(&site, &baseline, &scaled, bound).expect("compare");

    assert!(!raw_verdict.passed(), "the raw sums should drift past the bound");
    assert!(normalised.passed(), "{normalised:?}");
}

#[test]
fn the_gpu_separable_check_rejects_an_estimate_past_the_bound() {
    let client = test_gpu_client();
    let spec = WindowSpec::pair(70, 45, ChannelMode::Chroma);
    let site = gpu_window_site(&client, &spec);
    let baseline = site.scratch_outputs().expect("scratch");
    site.launch(WindowCandidate::Block32x8, &baseline)
        .expect("launch");

    let bound = WindowCandidate::Separable32x8.fidelity();
    let shifted = edited_gpu_accum(&client, &baseline, |accum, weight_sum, _max_weight| {
        accum[0] += 0.01 * weight_sum[0];
    });

    let verdict = compare_gpu_outputs(&site, &baseline, &shifted, bound).expect("compare");

    assert!(!verdict.passed());
}

#[test]
fn gpu_window_kernels_read_their_strength_and_offset_from_the_derived_words() {
    let client = test_gpu_client();

    for pair in [false, true] {
        for reference in [false, true] {
            let mut spec = WindowSpec::single(70, 45, ChannelMode::Luma);
            spec.pair = pair;
            spec.reference = reference;
            let site = gpu_window_site(&client, &spec);
            let outputs = site.scratch_outputs().expect("scratch");
            site.launch(WindowCandidate::Block32x8, &outputs).expect("launch");

            let max_weights: Vec<f32> = client.read(&outputs.max_weight).expect("read max");
            let all_in_range = max_weights
                .iter()
                .all(|weight| weight.is_finite() && (0.0..=1.0).contains(weight));
            let has_signal = max_weights.iter().any(|&weight| weight > 0.0);

            assert!(all_in_range, "{spec:?}: a weight left 0..=1");
            assert!(has_signal, "{spec:?}: every weight is zero");
        }
    }
}

#[test]
fn the_gpu_pilot_strength_word_gives_the_main_pass_weights() {
    let client = test_gpu_client();

    for reference in [false, true] {
        let mut main = WindowSpec::single(70, 45, ChannelMode::Chroma);
        main.reference = reference;
        let mut pilot = main;
        pilot.pilot = true;

        let main_site = gpu_window_site(&client, &main);
        let pilot_site = gpu_window_site(&client, &pilot);
        let main_outputs = main_site.scratch_outputs().expect("main scratch");
        let pilot_outputs = pilot_site.scratch_outputs().expect("pilot scratch");
        main_site
            .launch(WindowCandidate::Block32x8, &main_outputs)
            .expect("main launch");
        pilot_site
            .launch(WindowCandidate::Block32x8, &pilot_outputs)
            .expect("pilot launch");

        let main_planes = main_site.read_planes(&main_outputs).expect("main planes");
        let pilot_planes = pilot_site.read_planes(&pilot_outputs).expect("pilot planes");
        let diffs: Vec<PlaneDiff> = main_planes
            .iter()
            .zip(&pilot_planes)
            .map(|(expected, actual)| diff_plane(expected, actual))
            .collect();
        let verdict = Fidelity::Exact.judge(&diffs);
        assert!(verdict.passed(), "{main:?}: {verdict:?}");
    }
}

#[test]
fn a_larger_gpu_pair_offset_raises_the_weights() {
    let client = test_gpu_client();
    let spec = WindowSpec::pair(70, 45, ChannelMode::Luma);
    let mut weight_totals = Vec::new();

    for noise_offset in [0.0_f32, NOISE_OFFSET] {
        let mut site = gpu_window_site(&client, &spec);
        site.noise = upload_derived(&client, DERIVED_H2_INV_NORM, H2_INV_NORM, noise_offset);
        let outputs = site.scratch_outputs().expect("scratch");
        site.launch(WindowCandidate::Block32x8, &outputs).expect("launch");

        let weights: Vec<f32> = client.read(&outputs.weight_sum).expect("read weights");
        let total: f32 = weights.iter().sum();
        weight_totals.push(total);
    }

    let unshifted = weight_totals[0];
    let shifted = weight_totals[1];
    assert!(
        shifted > unshifted,
        "offset {NOISE_OFFSET}: {shifted} against {unshifted}"
    );
}
