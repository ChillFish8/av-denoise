use crate::bench_api::HostIo;
use crate::nlmeans::denoiser::lookahead_frames;
use crate::nlmeans::tests::helpers::make_client;
use crate::nlmeans::tests::models::{ModelFitter, PanShape, pan_clip};
use crate::nlmeans::*;
use crate::tune::gpu::read_f32;

const WIDTH: u32 = 192;
const HEIGHT: u32 = 128;
const RADIUS: u32 = 2;
const PAN: (u32, u32) = (4, 2);
const SIGMA: f32 = 2.0 / 255.0;
/// Enough frames for the window to fill behind the noise look-ahead, and a few submits after it.
const FRAMES: usize = (lookahead_frames(RADIUS) + 2 * RADIUS + 8) as usize;
/// Pixels kept from each edge, past the furthest neighbour's shift.
const MARGIN: u32 = 24;
/// How far over the grain level of two independent frames a warped neighbour may sit.
const GRAIN_SLACK: f32 = 1.25;

fn pass_params() -> NlmParams {
    NlmParams {
        temporal_radius: RADIUS,
        search_radius: 2,
        patch_radius: 2,
        strength: 1.2,
        self_weight: 1.0,
        channels: ChannelMode::Luma,
        prefilter: PrefilterMode::None,
        motion_compensation: MotionCompensationMode::Pass,
        hq: Some(HqParams::default()),
    }
}

/// The root mean square difference of two planes over the pixels at least [MARGIN] from each edge.
fn interior_rms(plane: &[f32], centre: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in MARGIN..HEIGHT - MARGIN {
        for x in MARGIN..WIDTH - MARGIN {
            let index = (y * WIDTH + x) as usize;
            let difference = f64::from(plane[index] - centre[index]);
            sum += difference * difference;
            count += 1;
        }
    }

    let mean = sum / count as f64;
    mean.sqrt() as f32
}

#[test]
fn hq_compensates_a_pan_on_the_pass() {
    let client = make_client();
    let shape = PanShape {
        width: WIDTH,
        height: HEIGHT,
        chroma_scale: (2, 2),
        shift: PAN,
        sigma: SIGMA,
    };
    let frames = pan_clip(shape, FRAMES, 7);
    let mode = MotionCompensationMode::Pass;
    let mut fitter = ModelFitter::new(&client, WIDTH, HEIGHT, mode);
    let params = pass_params();
    let mut denoiser = NlmDenoiser::new(&client, params, WIDTH, HEIGHT);
    let motion = fitter.motion();
    denoiser.set_shared_motion(motion);

    let mut outputs = 0;
    for frame in &frames {
        fitter.fit(&frame.luma);
        denoiser.push_frame(&frame.luma);
        let output = denoiser.denoise().expect("denoise failed");
        outputs += usize::from(output.is_some());
    }

    assert!(outputs > 0, "test premise: the window filled and denoised");

    let total_frames = denoiser.params.total_frames() as usize;
    let plane_len = (WIDTH * HEIGHT) as usize;
    let compensated = denoiser
        .compensated_input_buf
        .as_ref()
        .expect("the pass compensates motion");
    let ring = read_f32(&client, compensated, total_frames * plane_len).expect("the ring reads back");
    let raw_ring =
        read_f32(&client, &denoiser.input_buf, total_frames * plane_len).expect("the ring reads back");

    let centre_t = RADIUS as i32;
    let centre_slot = denoiser.phys_frame(centre_t) as usize;
    let centre = &ring[centre_slot * plane_len..(centre_slot + 1) * plane_len];
    let grain_level = 2.0f32.sqrt() * SIGMA;
    let bound = GRAIN_SLACK * grain_level;

    let offsets = (-(RADIUS as i32)..0).chain(1..=RADIUS as i32);
    for offset in offsets {
        let slot = denoiser.phys_frame(centre_t + offset) as usize;
        let warped = &ring[slot * plane_len..(slot + 1) * plane_len];
        let unwarped = &raw_ring[slot * plane_len..(slot + 1) * plane_len];
        let warped_rms = interior_rms(warped, centre);
        let unwarped_rms = interior_rms(unwarped, centre);

        assert!(
            unwarped_rms > 4.0 * bound,
            "test premise: neighbour {offset} differs from the centre unwarped, rms {unwarped_rms}"
        );
        assert!(
            warped_rms <= bound,
            "neighbour {offset}: warped rms {warped_rms} above the grain level bound {bound}"
        );
    }
}
