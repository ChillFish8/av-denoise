use super::helpers::{make_client, static_clip_params};
use crate::bench_api::HostIo;
use crate::motion::pass::ring::pass_reach;
use crate::nl4d::Nl4dDenoiser;
use crate::options::HqParams;
use crate::testing::signals::noisy_frames;

const SIZE: u32 = 64;
const FRAMES: u32 = 8;

/// Runs an auto-sigma nl4d stream and returns every output frame.
fn outputs(sample_every: u32) -> (Vec<Vec<f32>>, Nl4dDenoiser) {
    let client = make_client();
    let mut params = static_clip_params(1);
    params.hq = HqParams::default();
    let mut denoiser = Nl4dDenoiser::new(&client, params, SIZE, SIZE).expect("valid params");
    denoiser.sample_device_time(sample_every);

    let frames = noisy_frames(SIZE, SIZE, 1, FRAMES as usize);
    let mut outputs = Vec::new();
    for frame in &frames {
        denoiser.push_frame(frame);

        let denoised = denoiser.denoise().expect("denoise");
        outputs.extend(denoised);
    }

    denoiser
        .flush(|frame| outputs.push(frame.to_vec()))
        .expect("flush");

    (outputs, denoiser)
}

#[test]
fn sampling_device_time_leaves_the_output_unchanged() {
    let (untimed, _) = outputs(0);
    let (timed, _) = outputs(1);

    assert_eq!(timed, untimed);
}

#[test]
fn sampled_frames_report_device_time() {
    let (_, mut denoiser) = outputs(1);

    let timing = denoiser.timing();

    // A push reads a frame once the motion pass has run it, which the first pushes of a stream
    // do not.
    let reading_pushes = FRAMES - 2 * pass_reach(1);

    // RADV and every desktop Vulkan driver this runs on expose timestamp queries.
    assert_eq!(timing.device_samples, u64::from(reading_pushes));
    assert!(timing.device_time > std::time::Duration::ZERO);
}
