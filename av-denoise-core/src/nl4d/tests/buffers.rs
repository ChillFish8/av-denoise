use cubecl::prelude::*;
use cubecl::server::Handle;

use super::helpers::{
    RAMP_HEIGHT,
    RAMP_WIDTH,
    make_client,
    noisy_frames,
    ramp_clip,
    ramp_params,
    static_clip_params,
};
use crate::bench_api::HostIo;
use crate::collab::kernels::aggregate::weight_scale;
use crate::collab::kernels::transforms::dct_noise_profile;
use crate::nl4d::{Nl4dDenoiser, Nl4dParams};
use crate::nlmeans::denoiser::lookahead_frames;
use crate::nlmeans::mirror::MirroredBuffer;
use crate::nlmeans::{ChannelMode, HqParams, NlmDenoiser};
use crate::noise::tests::fold_reference::{SnapshotGap, relative_gap};
use crate::noise::tests::frames::MAX_RELATIVE;
use crate::noise::{DerivedValues, NOISE_CHANNELS, NOISE_CURVE_BINS, NoiseSnapshot, SIGMA_FLOOR};

const SIZE: u32 = 64;
/// Ten frames run as centres while the stream is pushed, after the noise look-ahead fills.
const STREAM_FRAMES: usize = 10 + lookahead_frames(2) as usize;

fn run_frames(params: Nl4dParams, width: u32, height: u32, frames: &[Vec<f32>]) -> Nl4dDenoiser {
    let client = make_client();
    let mut denoiser = Nl4dDenoiser::new(&client, params, width, height).expect("valid params");

    for frame in frames {
        denoiser.push_frame(frame);
        denoiser.denoise().expect("denoise");
    }

    denoiser
}

fn run_stream(params: Nl4dParams, count: usize) -> Nl4dDenoiser {
    let frames = noisy_frames(SIZE, SIZE, 1, count);
    run_frames(params, SIZE, SIZE, &frames)
}

fn read_handle<T: CubeElement>(handle: Handle) -> Vec<T> {
    let client = make_client();
    let bytes = client.read_one(handle).expect("the buffer reads back");

    T::from_bytes(&bytes).to_vec()
}

fn read_derived(denoiser: &Nl4dDenoiser) -> DerivedValues {
    let front = denoiser.front_for_test();
    let handle = front.derived_handle();
    let words: Vec<f32> = read_handle(handle);

    DerivedValues::from_words(&words)
}

fn gpu_snapshot(denoiser: &Nl4dDenoiser) -> NoiseSnapshot {
    denoiser
        .noise_snapshot()
        .expect("every front has a noise snapshot")
}

/// The scene reading's last frame sigma, scaled by the sigma scale and floored as the fold floors
/// it, `None` without a scene reading.
fn scaled_scene_sigma(front: &NlmDenoiser, snapshot: &NoiseSnapshot) -> Option<f32> {
    let scene = front.scene()?;
    let handle = scene.sigma_handle().clone();
    let words: Vec<f32> = read_handle(handle);

    let scaled = words[0] * snapshot.derived.sigma_scale;

    Some(scaled.max(SIGMA_FLOOR))
}

/// `snapshot` with channel 0's chains replaced by the scene sigma, as the fold replaces them.
fn with_scene_sigma(snapshot: &NoiseSnapshot, scene_sigma: f32) -> NoiseSnapshot {
    let replace = |chain: Option<[f32; NOISE_CHANNELS as usize]>| {
        let mut values = chain.unwrap_or_default();
        values[0] = scene_sigma;
        Some(values)
    };

    NoiseSnapshot {
        median: replace(snapshot.median),
        low: replace(snapshot.low),
        low_unboosted: replace(snapshot.low_unboosted),
        temporal_only: replace(snapshot.temporal_only),
        rho: Some(0.0),
        ..snapshot.clone()
    }
}

/// The derived values the fold's formulas give for the chains and curve of `snapshot`, with a
/// scene reading's sigma in place of the luma chains.
fn derived_from_chains(front: &NlmDenoiser, snapshot: &NoiseSnapshot) -> DerivedValues {
    let (_, _, channel_mode) = front.frame_shape();
    let channels = channel_mode.count() as usize;
    let settings = front.noise_settings_for_test();
    let coefficients = settings.fold.coefficients;
    let consumer = settings.fold.consumer;

    let Some(scene_sigma) = scaled_scene_sigma(front, snapshot) else {
        return coefficients.derive_host(snapshot, channels, consumer);
    };

    let replaced = with_scene_sigma(snapshot, scene_sigma);
    coefficients.derive_host(&replaced, channels, consumer)
}

/// Runs the ramp clip and checks the derived curve flag against `expected` and against the rules
/// the fold applies to the GPU chains.
fn assert_curve_flag(channels: ChannelMode, noise_map: bool, expected: bool) {
    let frames = ramp_clip(channels.count());
    let params = ramp_params(channels, noise_map, 1.0);
    let denoiser = run_frames(params, RAMP_WIDTH, RAMP_HEIGHT, &frames);
    let derived = read_derived(&denoiser);
    let snapshot = gpu_snapshot(&denoiser);
    let front = denoiser.front_for_test();
    let rules = derived_from_chains(front, &snapshot);

    let actual = derived.curve_valid;
    let fold_rules = rules.curve_valid;
    assert_eq!(actual, expected);
    assert_eq!(actual, fold_rules);
}

fn read_words<T: CubeElement>(mirror: &MirroredBuffer) -> Vec<T> {
    let handle = mirror.handle().clone();
    read_handle(handle)
}

#[test]
fn a_pinned_sigma_binds_a_zero_curve() {
    let params = static_clip_params(1);
    let denoiser = run_stream(params, STREAM_FRAMES);
    let front = denoiser.front_for_test();

    let curve_handle = front.noise_curve_handle();
    let curve: Vec<f32> = read_handle(curve_handle);
    let zero_curve = vec![0.0f32; NOISE_CURVE_BINS];

    assert_eq!(curve, zero_curve);
}

#[test]
fn an_estimated_derived_buffer_holds_the_gpu_sigma_and_weight_scale() {
    let mut params = static_clip_params(1);
    params.nlm.hq = Some(HqParams::default());
    let denoiser = run_stream(params, STREAM_FRAMES);
    let front = denoiser.front_for_test();

    let snapshot = gpu_snapshot(&denoiser);
    let scene_sigma = scaled_scene_sigma(front, &snapshot).expect("a luma front reads the scene");
    let profile = dct_noise_profile(0.0);
    let expected_scale = weight_scale(scene_sigma, &profile);
    let derived = read_derived(&denoiser);

    let sigma_bits = derived.sigma[0].to_bits();
    let expected_sigma_bits = scene_sigma.to_bits();
    let scale_gap = relative_gap(derived.weight_scale, expected_scale);

    assert!(scene_sigma > 0.0, "the noisy stream measures a sigma");
    assert_eq!(sigma_bits, expected_sigma_bits);
    assert!(
        scale_gap <= MAX_RELATIVE,
        "the weight scale is {scale_gap:e} apart"
    );
}

#[test]
fn the_derived_buffer_follows_the_gpu_chains() {
    for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
        let frames = ramp_clip(channels.count());
        let mut sampled = 0;
        let params = ramp_params(channels, true, 1.0);
        let client = make_client();
        let mut denoiser = Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("valid params");

        for (submit, frame) in frames.iter().enumerate() {
            denoiser.push_frame(frame);
            denoiser.denoise().expect("denoise");

            // No pass, and so no fold, runs until the noise look-ahead has filled the ring.
            if !denoiser.front_for_test().window_ready() {
                continue;
            }

            let snapshot = gpu_snapshot(&denoiser);
            if snapshot.temporal_only.is_some() {
                sampled += 1;
            }

            let bound = read_derived(&denoiser);
            let front = denoiser.front_for_test();
            let expected = derived_from_chains(front, &snapshot);
            let reference = NoiseSnapshot {
                derived: expected,
                ..snapshot.clone()
            };
            let gpu = NoiseSnapshot {
                derived: bound,
                ..snapshot
            };
            let (_, _, channel_mode) = front.frame_shape();
            let count = channel_mode.count() as usize;
            let gap = SnapshotGap::measure(&gpu, &reference, count);
            let structure_matches = gap.structure_matches;
            let derived_gap = gap.derived;

            assert!(
                structure_matches,
                "{channels:?} submit {submit}: flags or map mode"
            );
            assert!(
                derived_gap <= MAX_RELATIVE,
                "{channels:?} submit {submit}: derived values are {derived_gap:e} apart"
            );
        }

        assert!(sampled > 0, "{channels:?}: a submit folds a temporal sample");
    }
}

#[test]
fn the_curve_buffer_holds_the_gpu_curve() {
    let frames = ramp_clip(1);
    let params = ramp_params(ChannelMode::Luma, true, 1.0);
    let client = make_client();
    let mut denoiser = Nl4dDenoiser::new(&client, params, RAMP_WIDTH, RAMP_HEIGHT).expect("valid params");
    let mut curve_submits = 0;

    for frame in &frames {
        denoiser.push_frame(frame);
        denoiser.denoise().expect("denoise");

        // No pass, and so no fold, runs until the noise look-ahead has filled the ring.
        if !denoiser.front_for_test().window_ready() {
            continue;
        }

        let snapshot = gpu_snapshot(&denoiser);
        let front = denoiser.front_for_test();
        let curve_handle = front.noise_curve_handle();
        let words: Vec<f32> = read_handle(curve_handle);

        let expected = match snapshot.curve {
            Some((ratios, _)) if snapshot.derived.curve_valid => {
                curve_submits += 1;
                ratios.to_vec()
            },
            _ => vec![0.0f32; NOISE_CURVE_BINS],
        };
        assert_eq!(words, expected);
    }

    assert!(curve_submits > 0, "the ramp clip forms a curve");
}

#[test]
fn a_luma_front_with_the_noise_map_applies_the_curve() {
    assert_curve_flag(ChannelMode::Luma, true, true);
}

#[test]
fn a_luma_front_without_the_noise_map_skips_the_curve() {
    assert_curve_flag(ChannelMode::Luma, false, false);
}

#[test]
fn a_chroma_front_skips_the_curve() {
    assert_curve_flag(ChannelMode::Chroma, true, false);
}

#[test]
fn the_neighbour_table_follows_the_pass_centre() {
    let params = static_clip_params(1);
    let denoiser = run_stream(params, STREAM_FRAMES);
    let front = denoiser.front_for_test();
    let table = front
        .neighbour_slots_for_test()
        .expect("a temporal window has neighbours");

    let expected = [front.ring_slot(0), front.ring_slot(2)];
    let actual: Vec<u32> = read_words(table);
    assert_eq!(actual, expected);
}

#[test]
fn a_pinned_sigma_derived_buffer_holds_the_host_values() {
    let params = static_clip_params(1);
    let pinned = params.nlm.hq.and_then(|hq| hq.sigma_override);
    let sigma = pinned.expect("the clip pins its sigma");
    let denoiser = run_stream(params, STREAM_FRAMES);
    let front = denoiser.front_for_test();

    let handle = front.derived_handle();
    let client = make_client();
    let bytes = client.read_one(handle).expect("the derived buffer reads back");
    let words = f32::from_bytes(&bytes);
    let derived = DerivedValues::from_words(words);

    let sigma_bits = derived.sigma[0].to_bits();
    let pinned_bits = sigma.to_bits();

    assert_eq!(sigma_bits, pinned_bits);
}
