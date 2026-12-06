#![cfg(any(feature = "vulkan", feature = "metal", feature = "cuda", feature = "rocm"))]

use av_denoise::{
    Algorithm,
    ChannelIntent,
    ChromaSiting,
    DenoisingMode,
    Depth,
    FrameLayout,
    Nl4dOptions,
    PlaneOptions,
    Planes,
    Subsampling,
    TuningMode,
};
use av_denoise_vs::driver::{ClipShape, StreamDriver};

const CLIP_FRAMES: usize = 40;
const SEEK_FRAME: usize = 25;
const WIDTH: u32 = 96;
const HEIGHT: u32 = 64;

fn layout() -> FrameLayout {
    FrameLayout {
        width: WIDTH,
        height: HEIGHT,
        subsampling: Subsampling::Yuv420,
        depth: Depth::Eight,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

fn nl4d_options() -> PlaneOptions {
    PlaneOptions {
        accelerators: vec![av_denoise::testing::test_accelerator()],
        device: av_denoise::testing::test_device(),
        intent: ChannelIntent::LumaChroma,
        mode: DenoisingMode::Temporal { radius: 2 },
        algorithm: Algorithm::Nl4d(Nl4dOptions::default()),
        luma_strength: None,
        chroma_strength: None,
        luma_lambda_ht: None,
        chroma_lambda_ht: None,
        luma_sigma_scale: None,
        chroma_sigma_scale: None,
        luma_lambda_ht_scale: None,
        chroma_lambda_ht_scale: None,
        tuning: TuningMode::Off,
        deterministic: false,
    }
}

/// A small xorshift generator, so the clip is the same on every run.
fn pseudo_random(mut state: u64) -> u64 {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    state
}

/// One plane of a slow diagonal pan over a gradient, with fresh grain on every frame.
fn grained_plane(width: u32, height: u32, frame: usize, plane_seed: u64) -> Vec<u8> {
    let pixels = (width * height) as usize;
    let shift = frame as u32;

    (0..pixels)
        .map(|index| {
            let x = index as u32 % width;
            let y = index as u32 / width;
            let gradient = (x + shift + 2 * (y + shift)) % 150;
            let frame_salt = (frame as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let seed = (index as u64 + 1) ^ frame_salt ^ plane_seed;
            let grain = pseudo_random(seed) % 21;
            let value = 40 + gradient + grain as u32;
            value.min(235) as u8
        })
        .collect()
}

fn synthetic_clip(frame_layout: &FrameLayout) -> Vec<Planes> {
    let (chroma_width, chroma_height) = frame_layout.chroma_dims();

    (0..CLIP_FRAMES)
        .map(|frame| {
            let y_plane = grained_plane(frame_layout.width, frame_layout.height, frame, 1);
            let u_plane = grained_plane(chroma_width, chroma_height, frame, 2);
            let v_plane = grained_plane(chroma_width, chroma_height, frame, 3);

            Planes {
                y: y_plane,
                u: u_plane,
                v: v_plane,
            }
        })
        .collect()
}

fn driver(options: &PlaneOptions, frame_layout: FrameLayout) -> StreamDriver {
    let shape = ClipShape {
        layout: frame_layout,
        frames: CLIP_FRAMES,
        threads: 1,
    };

    StreamDriver::new(options, shape, None).expect("the driver builds")
}

/// Requests output `n` the way the VapourSynth filter does.
fn request(driver: &StreamDriver, frames: &[Planes], n: usize) -> Planes {
    driver.register(n);
    let fetch = |index: usize| Ok(frames[index].clone());
    let rendered = driver.render(n, fetch);
    driver.finish(n);

    rendered.expect("the frame renders")
}

#[test]
fn map_is_identical_after_a_seek() {
    let frame_layout = layout();
    let frames = synthetic_clip(&frame_layout);
    let options = nl4d_options();

    let streaming = driver(&options, frame_layout);
    for n in 0..SEEK_FRAME {
        request(&streaming, &frames, n);
    }

    let streamed = request(&streaming, &frames, SEEK_FRAME);

    let seeking = driver(&options, frame_layout);
    let seeked = request(&seeking, &frames, SEEK_FRAME);

    assert!(seeked.y == streamed.y, "luma differs after a seek");
    assert!(seeked.u == streamed.u, "u differs after a seek");
    assert!(seeked.v == streamed.v, "v differs after a seek");
}
