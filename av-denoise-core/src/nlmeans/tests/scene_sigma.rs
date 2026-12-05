use super::helpers::{make_client, seeded_unit_gaussian};
use crate::bench_api::HostIo;
use crate::motion::MotionCompensationMode;
use crate::nl4d::{Nl4dDenoiser, Nl4dParams};
use crate::nlmeans::{ChannelMode, HqParams, NlmDenoiser, NlmParams};

const WIDTH: u32 = 128;
const HEIGHT: u32 = 96;
const FRAMES: usize = 16;

/// The level of the constant clip, normalised.
const LEVEL: f32 = 0.5;

/// The grain sigma of the held clip, normalised.
const HELD_SIGMA: f32 = 3.0 / 255.0;

/// A clip of one flat grey, which reads no grain at all.
fn constant_clip() -> Vec<Vec<f32>> {
    let frame = vec![LEVEL; (WIDTH * HEIGHT) as usize];

    vec![frame; FRAMES]
}

/// A clip of one grainy frame held for every frame, whose stacks read no temporal grain.
fn held_clip() -> Vec<Vec<f32>> {
    let frame: Vec<f32> = (0..WIDTH * HEIGHT)
        .map(|pixel| LEVEL + seeded_unit_gaussian(pixel, 11) * HELD_SIGMA)
        .collect();

    vec![frame; FRAMES]
}

fn hq_params() -> NlmParams {
    NlmParams {
        temporal_radius: 2,
        channels: ChannelMode::Luma,
        motion_compensation: MotionCompensationMode::Pass,
        hq: Some(HqParams::default()),
        ..NlmParams::default()
    }
}

/// Every output frame of `denoiser` over `frames`, in emit order.
fn denoise_all(denoiser: &mut impl HostIo, frames: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut outputs = Vec::new();

    for frame in frames {
        denoiser.push_frame(frame);
        let output = denoiser.denoise().expect("denoise failed");
        outputs.extend(output);
    }

    denoiser
        .flush(|output| outputs.push(output.to_vec()))
        .expect("flush failed");

    outputs
}

fn assert_finite(outputs: &[Vec<f32>], case: &str) {
    assert_eq!(outputs.len(), FRAMES, "{case}: one output per frame");

    for (index, output) in outputs.iter().enumerate() {
        let finite = output.iter().all(|value| value.is_finite());
        assert!(finite, "{case}: output {index} holds a value that is not finite");
    }
}

/// Every output frame of an NLM-HQ front over `frames`, checking each pass bound a usable luma
/// sigma and patch weight scale.
fn nlm_outputs(frames: &[Vec<f32>], case: &str) -> Vec<Vec<f32>> {
    let client = make_client();
    let params = hq_params();
    let mut denoiser = NlmDenoiser::new(&client, params, WIDTH, HEIGHT);
    let mut outputs = Vec::new();

    for frame in frames {
        denoiser.push_frame(frame);
        let output = denoiser.denoise().expect("denoise failed");
        let Some(output) = output else {
            continue;
        };

        let snapshot = denoiser.noise_snapshot().expect("the noise state reads back");
        let derived = snapshot.derived;
        assert!(
            derived.sigma[0] > 0.0,
            "{case}: the luma sigma is {}",
            derived.sigma[0]
        );
        assert!(
            derived.h2_inv_norm.is_finite(),
            "{case}: the patch weight scale is {}",
            derived.h2_inv_norm
        );
        outputs.push(output);
    }

    denoiser
        .flush(|output| outputs.push(output.to_vec()))
        .expect("flush failed");

    outputs
}

fn nl4d_outputs(frames: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let client = make_client();
    let params = Nl4dParams::default();
    let built = Nl4dDenoiser::new(&client, params, WIDTH, HEIGHT);
    let mut denoiser = built.expect("construction failed");

    denoise_all(&mut denoiser, frames)
}

#[test]
fn hq_on_a_constant_clip_stays_finite() {
    let frames = constant_clip();
    let outputs = nlm_outputs(&frames, "NLM-HQ, constant clip");

    assert_finite(&outputs, "NLM-HQ, constant clip");
}

#[test]
fn hq_on_a_held_clip_stays_finite() {
    let frames = held_clip();
    let outputs = nlm_outputs(&frames, "NLM-HQ, held clip");

    assert_finite(&outputs, "NLM-HQ, held clip");
}

#[test]
fn nl4d_on_a_constant_clip_stays_finite() {
    let frames = constant_clip();
    let outputs = nl4d_outputs(&frames);

    assert_finite(&outputs, "nl4d, constant clip");
}

#[test]
fn nl4d_on_a_held_clip_stays_finite() {
    let frames = held_clip();
    let outputs = nl4d_outputs(&frames);

    assert_finite(&outputs, "nl4d, held clip");
}
