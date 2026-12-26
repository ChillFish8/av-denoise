use crate::bench_api::HostIo;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nlmeans::tests::helpers::*;
use crate::nlmeans::*;
use crate::options::*;

/// A pinned HQ sigma, so each test window denoises without a noise look-ahead.
const PINNED_SIGMA: f32 = 4.0 / 255.0;

/// Builds a flat frame with a bright square at `(square_x, square_y)`.
fn frame_with_square(
    width: u32,
    height: u32,
    background: f32,
    square_x: u32,
    square_y: u32,
    square_size: u32,
    square_value: f32,
) -> Vec<f32> {
    let mut frame = vec![background; (width * height) as usize];
    for offset_y in 0..square_size {
        for offset_x in 0..square_size {
            let x = square_x + offset_x;
            let y = square_y + offset_y;
            if x < width && y < height {
                frame[(y * width + x) as usize] = square_value;
            }
        }
    }

    frame
}

#[test]
fn motion_compensation_uniform_passthrough() {
    let client = make_client();
    let width = 32;
    let height = 32;
    let frame = make_uniform_frame(width, height, 1, 0.5);

    let params = NlmParams {
        temporal_radius: 1,
        search_radius: 2,
        patch_radius: 2,
        strength: 1.2,
        self_weight: 1.0,
        channels: ChannelMode::Luma,
        prefilter: PrefilterMode::None,
        hq: Some(HqParams::with_sigma(PINNED_SIGMA)),
    };

    let mut denoiser = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");
    denoiser.push_frame(&frame);
    denoiser.push_frame(&frame);
    denoiser.push_frame(&frame);
    let result = denoiser.denoise().unwrap().unwrap();

    assert_eq!(result.len(), (width * height) as usize);
    for (i, &value) in result.iter().enumerate() {
        assert!(value.is_finite(), "pixel {i}: non-finite output {value}");
        assert!(
            (value - 0.5).abs() < 1e-3,
            "pixel {i}: expected 0.5 (uniform input passthrough), got {value}"
        );
    }
}

#[test]
fn motion_compensation_with_bilateral_finite() {
    let client = make_client();
    let width = 32;
    let height = 32;
    let frame = make_uniform_frame(width, height, 1, 0.5);

    let params = NlmParams {
        temporal_radius: 1,
        search_radius: 2,
        patch_radius: 2,
        strength: 1.2,
        self_weight: 1.0,
        channels: ChannelMode::Luma,
        prefilter: PrefilterMode::Bilateral {
            sigma_s: 1.0,
            sigma_r: 0.1,
        },
        hq: Some(HqParams::with_sigma(PINNED_SIGMA)),
    };

    let mut denoiser = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");
    denoiser.push_frame(&frame);
    denoiser.push_frame(&frame);
    denoiser.push_frame(&frame);
    let result = denoiser.denoise().unwrap().unwrap();

    assert_eq!(result.len(), (width * height) as usize);
    for (i, &value) in result.iter().enumerate() {
        assert!(value.is_finite(), "pixel {i}: non-finite output {value}");
        assert!(
            (-0.01..=1.01).contains(&value),
            "pixel {i}: out-of-range output {value}"
        );
    }
}

#[test]
fn motion_compensation_translating_square_preserves_centre() {
    let client = make_client();
    let width = 32u32;
    let height = 32u32;
    let background = 0.3;
    let square_value = 0.8;
    let square_size = 4u32;

    // The square moves 2 px diagonally per frame, so without motion compensation the temporal
    // kernel would see misaligned content. The centre frame's square sits at (14, 14).
    let previous_frame = frame_with_square(width, height, background, 12, 12, square_size, square_value);
    let centre_frame = frame_with_square(width, height, background, 14, 14, square_size, square_value);
    let next_frame = frame_with_square(width, height, background, 16, 16, square_size, square_value);

    let params = NlmParams {
        temporal_radius: 1,
        search_radius: 2,
        patch_radius: 2,
        strength: 1.2,
        self_weight: 1.0,
        channels: ChannelMode::Luma,
        prefilter: PrefilterMode::None,
        hq: Some(HqParams::with_sigma(PINNED_SIGMA)),
    };

    let mut denoiser = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");
    denoiser.push_frame(&previous_frame);
    denoiser.push_frame(&centre_frame);
    denoiser.push_frame(&next_frame);
    let result = denoiser.denoise().unwrap().unwrap();

    assert_eq!(result.len(), (width * height) as usize);
    for (i, &value) in result.iter().enumerate() {
        assert!(value.is_finite(), "pixel {i}: non-finite output {value}");
        assert!(
            (-0.01..=1.01).contains(&value),
            "pixel {i}: out-of-range output {value}"
        );
    }

    // Integer-pixel warping can soften the square's edges, so the square's centre pixel only has
    // to stay above halfway between the background and the square.
    let halfway = (background + square_value) * 0.5;
    let centre_value = result[(15 * width + 15) as usize];
    assert!(
        centre_value > halfway,
        "centre of moving square should remain above halfway between bg ({background}) \
         and sq_val ({square_value}) (= {halfway}), got {centre_value}",
    );

    // A neighbour square warped to the wrong place would brighten the background.
    let background_value = result[(2 * width + 2) as usize];
    assert!(
        (background_value - background).abs() < 0.05,
        "background pixel (2, 2) should stay near {background}, got {background_value} \
         (MC may be warping neighbour squares into the background region)",
    );
}

/// A 1084x1084 frame gives the pass's fine grid 271x271 blocks, an odd count whose unpadded
/// per-neighbour stride is not a 32-byte multiple.
///
/// wgpu rejects a binding offset that is not a multiple of `min_storage_buffer_offset_alignment`,
/// so the second neighbour's warp fails unless the motion field pads its stride.
#[test]
fn motion_compensation_odd_block_count_dispatch_succeeds() {
    let client = make_client();
    let width = 1084u32;
    let height = 1084u32;
    let frame = make_uniform_frame(width, height, 1, 0.5);

    let params = NlmParams {
        temporal_radius: 1,
        search_radius: 2,
        patch_radius: 2,
        strength: 1.2,
        self_weight: 1.0,
        channels: ChannelMode::Luma,
        prefilter: PrefilterMode::None,
        hq: Some(HqParams::with_sigma(PINNED_SIGMA)),
    };
    let align = test_align();
    let motion_ctx = fine_motion_ctx(width, height, 0, align);
    assert_eq!(
        motion_ctx.blocks_x * motion_ctx.blocks_y,
        73441,
        "test premise: this geometry gives an odd block count"
    );

    let mut denoiser = NlmDenoiser::new(&client, params, width, height).expect("build denoiser");
    denoiser.push_frame(&frame);
    denoiser.push_frame(&frame);
    denoiser.push_frame(&frame);
    let result = denoiser.denoise().unwrap().unwrap();

    assert_eq!(result.len(), (width * height) as usize);
    for (i, &value) in result.iter().enumerate() {
        assert!(value.is_finite(), "pixel {i}: non-finite output {value}");
        assert!(
            (value - 0.5).abs() < 1e-3,
            "pixel {i}: expected 0.5 (uniform input passthrough), got {value}"
        );
    }
}
