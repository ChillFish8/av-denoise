use super::helpers::*;
use crate::bench_api::HostIo;
use crate::front::{FrameFront, lookahead_frames};
use crate::nl4d::{Nl4dDenoiser, Nl4dParams};
use crate::nlmeans::*;
use crate::noise::NOISE_WINDOW_RADIUS;
use crate::options::{ChannelMode, HqParams};
use crate::testing::signals::panning_frames;

const PAN_WIDTH: u32 = 256;
const PAN_HEIGHT: u32 = 192;
const PAN_SHIFT: u32 = 3;
const PAN_SIGMA: f32 = 2.0 / 255.0;
const PAN_SEED: u32 = 7;

fn nl4d_pan_params(temporal_radius: u32) -> Nl4dParams {
    Nl4dParams {
        channels: ChannelMode::Luma,
        temporal_radius,
        grain_data: true,
        ..Nl4dParams::default()
    }
}

fn hq_params(temporal_radius: u32) -> NlmParams {
    NlmParams {
        temporal_radius,
        search_radius: 2,
        patch_radius: 2,
        strength: 1.2,
        self_weight: 1.0,
        channels: ChannelMode::Luma,
        prefilter: PrefilterMode::None,
        hq: Some(HqParams::default()),
    }
}

/// Pushes and submits every frame of `frames`, as an engine does.
fn run_nl4d(params: Nl4dParams, frames: &[Vec<f32>]) -> Nl4dDenoiser {
    let gpu_client = crate::testing::test_gpu_client();
    let mut denoiser =
        Nl4dDenoiser::new(&gpu_client, params, PAN_WIDTH, PAN_HEIGHT).expect("construction failed");

    for frame in frames {
        denoiser.push_frame(frame);
        denoiser.denoise().expect("denoise failed");
    }

    denoiser
}

/// The temporal sample sigma the history holds for stream frame `frame`, `None` without a sample.
fn history_sigma(front: &FrameFront, frame: u32) -> Option<f32> {
    let noise = front.measured_noise().expect("the noise is measured");
    let (reading, _) = noise.read_history_frame(frame);

    reading.sample.map(|sample| sample.sigma[0])
}

fn assert_within(value: f32, reference: f32, tolerance: f32, label: &str) {
    let rel_err = (value - reference).abs() / reference;
    assert!(
        rel_err <= tolerance,
        "{label}: {value} vs {reference} (rel err {rel_err:.4})"
    );
}

#[test]
fn held_frames_do_not_enter_the_window() {
    const HELD: [usize; 2] = [3, 7];
    let frame_count = lookahead_frames(2) as usize + 5;
    let frames = panning_frames(PAN_WIDTH, PAN_HEIGHT, PAN_SHIFT, frame_count, PAN_SIGMA, PAN_SEED);
    let mut with_held = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        with_held.push(frame.clone());
        if HELD.contains(&index) {
            with_held.push(frame.clone());
        }
    }

    let plain_params = nl4d_pan_params(2);
    let held_params = nl4d_pan_params(2);
    let plain = run_nl4d(plain_params, &frames);
    let held = run_nl4d(held_params, &with_held);

    // Each held copy follows its frame, so it lands one stream frame later per earlier copy. The
    // frame it copies reads against it and finds no noise.
    let front = held.front_for_test();
    for (copies_before, &index) in HELD.iter().enumerate() {
        let held_frame = (index + copies_before) as u32;
        let sigma = history_sigma(front, held_frame);
        assert_eq!(
            sigma, None,
            "the held frame at stream frame {held_frame} has a sample"
        );
    }

    let plain_snapshot = plain.noise_snapshot().expect("the noise state reads back");
    let held_snapshot = held.noise_snapshot().expect("the noise state reads back");
    let plain_sigma = plain_snapshot.derived.sigma[0];
    let held_sigma = held_snapshot.derived.sigma[0];
    assert_within(held_sigma, plain_sigma, 0.15, "derived sigma with held frames");
}

#[test]
fn released_frames_are_bit_identical_to_pushed_frames() {
    let pushes = lookahead_frames(2) as usize + 4;
    let frames = panning_frames(PAN_WIDTH, PAN_HEIGHT, PAN_SHIFT, pushes, PAN_SIGMA, PAN_SEED);
    let client = make_client();
    let params = hq_params(2);
    let total_frames = params.total_frames();
    let mut denoiser = NlmDenoiser::new(&client, params, PAN_WIDTH, PAN_HEIGHT).expect("build denoiser");
    let depth = denoiser.lookahead_depth();
    let expected_depth = lookahead_frames(2) as usize;
    assert_eq!(depth, expected_depth, "a measuring front looks ahead");

    let frame_len = (PAN_WIDTH * PAN_HEIGHT) as usize;
    for (index, frame) in frames.iter().enumerate() {
        denoiser.push_frame(frame);
        denoiser.denoise().expect("denoise failed");

        let Some(released) = index.checked_sub(depth) else {
            assert_eq!(denoiser.real_pushes(), 0, "push {index} released a frame early");
            continue;
        };

        assert_eq!(denoiser.real_pushes(), released + 1, "one release per push");

        let newest_slot = denoiser.ring_slot(total_frames - 1) as usize;
        let ring = denoiser.input_ring();
        let ring_values: Vec<f32> = client.read(ring).expect("the ring reads back");
        let start = newest_slot * frame_len;
        let stored = &ring_values[start..start + frame_len];

        let stored_bits: Vec<u32> = stored.iter().map(|value| value.to_bits()).collect();
        let pushed_bits: Vec<u32> = frames[released].iter().map(|value| value.to_bits()).collect();
        assert!(
            stored_bits == pushed_bits,
            "released frame {released} differs from the pushed frame"
        );
    }
}

/// A measuring radius 2 front, at the pan size.
fn scene_front() -> NlmDenoiser {
    let client = make_client();
    let params = hq_params(2);

    NlmDenoiser::new(&client, params, PAN_WIDTH, PAN_HEIGHT).expect("build denoiser")
}

/// Pushes one scene and flushes it, returning every output in emit order.
fn scene_outputs(frames: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut denoiser = scene_front();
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

/// Pushes one scene and flushes it, returning the derived luma sigma of each pass.
fn scene_pass_sigmas(frames: &[Vec<f32>]) -> Vec<f32> {
    let mut denoiser = scene_front();
    let mut sigmas = Vec::new();
    let mut sample = |front: &NlmDenoiser| {
        let snapshot = front.noise_snapshot().expect("the noise state reads back");
        sigmas.push(snapshot.derived.sigma[0]);
    };

    for frame in frames {
        denoiser.push_frame(frame);

        let output = denoiser.denoise_submit().expect("denoise failed");
        if output.is_some() {
            sample(&denoiser);
        }
    }

    let mut flushed = 0;
    let target = denoiser.flush_target();
    while flushed < target {
        let step = denoiser.flush_step().expect("flush step failed");
        if step.is_none() {
            continue;
        }

        sample(&denoiser);
        flushed += 1;
    }

    sigmas
}

/// The index of the frame in `frames` closest to `output`.
fn nearest_frame(output: &[f32], frames: &[Vec<f32>]) -> usize {
    let distance = |frame: &Vec<f32>| -> f32 {
        let pairs = frame.iter().zip(output);
        pairs.map(|(input, denoised)| (input - denoised).powi(2)).sum()
    };
    let distances: Vec<f32> = frames.iter().map(distance).collect();
    let nearest = distances
        .iter()
        .enumerate()
        .min_by(|left, right| left.1.total_cmp(right.1));

    nearest.map(|(index, _)| index).expect("a scene has frames")
}

#[test]
fn short_scene_windows_cover_the_whole_scene() {
    let longest = 20;
    let frames = panning_frames(PAN_WIDTH, PAN_HEIGHT, PAN_SHIFT, longest, PAN_SIGMA, PAN_SEED);
    let whole_scene_limit = NOISE_WINDOW_RADIUS as usize + 1;
    // Each frame's cells are read from a stack two frames either side of it, so the first
    // window's last reading also reads the two frames past the window.
    let first_window = &frames[..whole_scene_limit + 2];
    let first_window_sigmas = scene_pass_sigmas(first_window);

    for length in [1, 8, longest] {
        let scene = &frames[..length];
        let outputs = scene_outputs(scene);
        assert_eq!(
            outputs.len(),
            length,
            "a {length} frame scene emits each frame once"
        );

        // Each pan frame is shifted `PAN_SHIFT` pixels from the last over texture, so a denoised frame is
        // far closer to its own input than to any other, and the nearest input gives its index.
        for (index, output) in outputs.iter().enumerate() {
            let nearest = nearest_frame(output, scene);
            assert_eq!(
                nearest, index,
                "output {index} of a {length} frame scene is out of order"
            );
        }

        let sigmas = scene_pass_sigmas(scene);
        assert_eq!(
            sigmas.len(),
            length,
            "a {length} frame scene runs one pass per frame"
        );

        if length <= whole_scene_limit {
            let first = sigmas[0];
            assert!(
                sigmas.iter().all(|&sigma| (sigma - first).abs() <= 1e-6),
                "every window of a {length} frame scene is the whole scene: {sigmas:?}"
            );
            continue;
        }

        // The first centre's window stops at the scene start, so it holds the scene's first
        // `NOISE_WINDOW_RADIUS + 1` frames and reads like a scene of only those and the frames
        // its last stack reads.
        assert_eq!(sigmas[0], first_window_sigmas[0]);
    }
}
