use bytemuck::Pod;

use super::helpers::{RAMP_HEIGHT, RAMP_WIDTH, make_client, ramp_clip, ramp_params, static_clip_params};
use crate::bench_api::HostIo;
use crate::collab::constants::{dct_noise_profile, weight_scale};
use crate::front::{FrameFront, lookahead_frames};
use crate::gpu::{GpuBuffer, GpuClient, MirroredBuffer};
use crate::nl4d::{Nl4dDenoiser, Nl4dParams};
use crate::noise::tests::fold_reference::{SnapshotGap, relative_gap};
use crate::noise::tests::frames::MAX_RELATIVE;
use crate::noise::{DerivedValues, NOISE_CHANNELS, NoiseSnapshot, SIGMA_FLOOR};
use crate::options::{ChannelMode, HqParams};
use crate::testing::signals::noisy_frames;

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

fn read_buffer<T: Pod>(client: &GpuClient, buffer: &GpuBuffer) -> Vec<T> {
    client.read(buffer).expect("the buffer reads back")
}

fn read_derived(denoiser: &Nl4dDenoiser) -> DerivedValues {
    let front = denoiser.front_for_test();
    let client = front.client();
    let buffer = front.derived_buffer();
    let words: Vec<f32> = read_buffer(client, &buffer);

    DerivedValues::from_words(&words)
}

fn gpu_snapshot(denoiser: &Nl4dDenoiser) -> NoiseSnapshot {
    denoiser
        .noise_snapshot()
        .expect("every front has a noise snapshot")
}

/// The scaled scene sigmas the fold writes into the derived buffer, `None` on a front without a
/// scene reading.
fn scaled_scene_sigmas(front: &FrameFront, snapshot: &NoiseSnapshot) -> Option<[f32; 2]> {
    let scene = front.scene()?;
    let client = front.client();
    let buffer = scene.sigma_buffer();
    let words: Vec<f32> = read_buffer(client, buffer);
    let (_, _, channel_mode) = front.frame_shape();
    let channels = channel_mode.count() as usize;

    let mut sigmas = [0.0_f32; 2];
    for (channel, slot) in sigmas.iter_mut().enumerate().take(channels) {
        let scaled = words[channel] * snapshot.derived.sigma_scale;
        *slot = scaled.max(SIGMA_FLOOR);
    }

    Some(sigmas)
}

/// `snapshot` with active channels replaced by the scene sigmas, as the fold replaces them.
fn with_scene_sigmas(snapshot: &NoiseSnapshot, scene_sigmas: [f32; 2], channels: usize) -> NoiseSnapshot {
    let replace = |chain: Option<[f32; NOISE_CHANNELS as usize]>| {
        let mut values = chain.unwrap_or_default();
        values[..channels].copy_from_slice(&scene_sigmas[..channels]);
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

/// The derived values the fold's formulas give for the chains of `snapshot`, with a scene
/// reading's sigmas in place of the chains.
fn derived_from_chains(front: &FrameFront, snapshot: &NoiseSnapshot) -> DerivedValues {
    let (_, _, channel_mode) = front.frame_shape();
    let channels = channel_mode.count() as usize;
    let settings = front.noise_settings_for_test();
    let coefficients = settings.fold.coefficients;
    let consumer = settings.fold.consumer;

    let Some(scene_sigmas) = scaled_scene_sigmas(front, snapshot) else {
        return coefficients.derive_host(snapshot, channels, consumer);
    };

    let replaced = with_scene_sigmas(snapshot, scene_sigmas, channels);
    coefficients.derive_host(&replaced, channels, consumer)
}

fn read_words<T: Pod>(client: &GpuClient, mirror: &MirroredBuffer) -> Vec<T> {
    read_buffer(client, mirror.buffer())
}

#[test]
fn an_estimated_derived_buffer_holds_the_gpu_sigma_and_weight_scale() {
    let mut params = static_clip_params(1);
    params.hq = HqParams::default();
    let denoiser = run_stream(params, STREAM_FRAMES);
    let front = denoiser.front_for_test();

    let snapshot = gpu_snapshot(&denoiser);
    let scene_sigmas = scaled_scene_sigmas(front, &snapshot).expect("a luma front reads the scene");
    let scene_sigma = scene_sigmas[0];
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
        let params = ramp_params(channels, 1.0);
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

            assert!(structure_matches, "{channels:?} submit {submit}: chains differ");
            assert!(
                derived_gap <= MAX_RELATIVE,
                "{channels:?} submit {submit}: derived values are {derived_gap:e} apart"
            );
        }
    }
}

#[test]
fn the_neighbour_table_follows_the_pass_centre() {
    let params = static_clip_params(1);
    let denoiser = run_stream(params, STREAM_FRAMES);
    let front = denoiser.front_for_test();
    let table = front
        .neighbour_slots_for_test()
        .expect("a temporal window has neighbours");

    let client = front.client();
    let expected = [front.ring_slot(0), front.ring_slot(2)];
    let actual: Vec<u32> = read_words(client, table);
    assert_eq!(actual, expected);
}

#[test]
fn a_pinned_sigma_derived_buffer_holds_the_host_values() {
    let params = static_clip_params(1);
    let pinned = params.hq.sigma_override;
    let sigma = pinned.expect("the clip pins its sigma");
    let denoiser = run_stream(params, STREAM_FRAMES);
    let front = denoiser.front_for_test();
    let client = front.client();

    let buffer = front.derived_buffer();
    let words: Vec<f32> = read_buffer(client, &buffer);
    let derived = DerivedValues::from_words(&words);

    let sigma_bits = derived.sigma[0].to_bits();
    let pinned_bits = sigma.to_bits();

    assert_eq!(sigma_bits, pinned_bits);
}
