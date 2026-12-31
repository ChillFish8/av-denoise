#![cfg(any(feature = "vulkan", feature = "metal"))]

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
    StabilizeStrength,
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
        luma_wiener: None,
        chroma_wiener: None,
        luma_stabilize: None,
        chroma_stabilize: None,
        luma_stabilize_smoothing: None,
        chroma_stabilize_smoothing: None,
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

    StreamDriver::new(options, shape).expect("the driver builds")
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

#[test]
fn stabilised_seek_matches_streaming_bit_exact() {
    let frame_layout = layout();
    let frames = synthetic_clip(&frame_layout);
    let options = PlaneOptions {
        algorithm: Algorithm::Nl4d(Nl4dOptions {
            stabilize: Some(StabilizeStrength::MEDIUM),
            ..Nl4dOptions::default()
        }),
        ..nl4d_options()
    };

    let streaming = driver(&options, frame_layout);
    for frame_index in 0..SEEK_FRAME {
        request(&streaming, &frames, frame_index);
    }
    let streamed = request(&streaming, &frames, SEEK_FRAME);

    let seeking = driver(&options, frame_layout);
    let seeked = request(&seeking, &frames, SEEK_FRAME);

    assert_eq!(
        seeked.y, streamed.y,
        "Y plane differed between seek and streaming"
    );
    assert_eq!(
        seeked.u, streamed.u,
        "U plane differed between seek and streaming"
    );
    assert_eq!(
        seeked.v, streamed.v,
        "V plane differed between seek and streaming"
    );
}

#[test]
fn stabilised_shuffled_driver_matches_streaming_bit_exact() {
    let frame_layout = layout();
    let frames = synthetic_clip(&frame_layout);
    let order = [
        25_usize, 0, 39, 12, 13, 14, 1, 38, 7, 30, 31, 3, 20, 21, 39, 19, 0, 26,
    ];

    for strength in [StabilizeStrength::MEDIUM, StabilizeStrength::HIGH] {
        let options = PlaneOptions {
            algorithm: Algorithm::Nl4d(Nl4dOptions {
                stabilize: Some(strength),
                ..Nl4dOptions::default()
            }),
            ..nl4d_options()
        };

        let linear = driver(&options, frame_layout);
        let streamed: Vec<Planes> = (0..CLIP_FRAMES)
            .map(|frame_index| request(&linear, &frames, frame_index))
            .collect();

        let shuffled = driver(&options, frame_layout);
        for &frame_index in &order {
            let got = request(&shuffled, &frames, frame_index);
            assert_eq!(
                got.y, streamed[frame_index].y,
                "{strength:?}: Y diverged in shuffled StreamDriver at frame {frame_index}"
            );
            assert_eq!(
                got.u, streamed[frame_index].u,
                "{strength:?}: U diverged in shuffled StreamDriver at frame {frame_index}"
            );
            assert_eq!(
                got.v, streamed[frame_index].v,
                "{strength:?}: V diverged in shuffled StreamDriver at frame {frame_index}"
            );
        }
    }
}

#[test]
fn stabilised_seek_after_cut_is_bit_identical() {
    let frame_layout = layout();
    let (chroma_width, chroma_height) = frame_layout.chroma_dims();
    let cut_frame = SEEK_FRAME - 3;

    let mut frames = synthetic_clip(&frame_layout);
    for (frame_index, planes) in frames.iter_mut().enumerate() {
        if frame_index < cut_frame {
            planes.y.fill(32);
            planes.u.fill(110);
            planes.v.fill(146);
        } else {
            let y_len = (frame_layout.width * frame_layout.height) as usize;
            let c_len = (chroma_width * chroma_height) as usize;
            for (idx, sample) in planes.y[..y_len].iter_mut().enumerate() {
                let col = (idx as u32 % frame_layout.width) as u8;
                let row = (idx as u32 / frame_layout.width) as u8;
                *sample = 180_u8.saturating_add((col.wrapping_add(row)) % 40);
            }

            planes.u[..c_len].fill(140);
            planes.v[..c_len].fill(115);
        }
    }

    let options = PlaneOptions {
        algorithm: Algorithm::Nl4d(Nl4dOptions {
            stabilize: Some(StabilizeStrength::MEDIUM),
            ..Nl4dOptions::default()
        }),
        ..nl4d_options()
    };

    let streaming = driver(&options, frame_layout);
    for frame_index in 0..SEEK_FRAME {
        request(&streaming, &frames, frame_index);
    }
    let streamed = request(&streaming, &frames, SEEK_FRAME);

    let seeking = driver(&options, frame_layout);
    let seeked = request(&seeking, &frames, SEEK_FRAME);

    assert_eq!(
        seeked.y, streamed.y,
        "Y must be bit-identical after cut inside warmup window"
    );
    assert_eq!(
        seeked.u, streamed.u,
        "U must be bit-identical after cut inside warmup window"
    );
    assert_eq!(
        seeked.v, streamed.v,
        "V must be bit-identical after cut inside warmup window"
    );
}
