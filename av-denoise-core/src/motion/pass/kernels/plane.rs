use cubecl::prelude::*;

/// Averages the channels of one interleaved frame into a single plane the pass reads.
///
/// The frame starts `offset` values into `frames` and holds `channels` values per pixel, 1 or 2. A
/// frame of one channel is copied as it is.
#[cube(launch_unchecked)]
pub fn pass_frame_plane(
    frames: &[f32],
    plane: &mut [f32],
    offset: u32,
    pixels: u32,
    #[comptime] channels: u32,
) {
    let pixel = ABSOLUTE_POS;
    if pixel >= pixels as usize {
        terminate!();
    }

    let first = offset as usize + pixel * channels as usize;
    let mut total = 0.0f32;

    #[unroll]
    for channel in 0..channels {
        total += frames[first + channel as usize];
    }

    plane[pixel] = total / channels as f32;
}
