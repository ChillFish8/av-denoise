use cubecl::prelude::*;
use cubecl::terminate;

/// Blurs each row of `plane` with `weights`, repeating the edge sample past the plane's edges.
#[cube(launch_unchecked)]
pub fn pass_guide_rows(
    plane: &[f32],
    weights: &[f32],
    rows: &mut [f32],
    width: u32,
    height: u32,
    #[comptime] radius: u32,
) {
    let x = ABSOLUTE_POS_X;
    let y = ABSOLUTE_POS_Y;

    if x >= width || y >= height {
        terminate!();
    }

    let taps = comptime!(2 * radius + 1);
    let last_x = width as i32 - 1;
    let row_base = y * width;
    let mut total = 0.0f32;

    for tap in 0..taps {
        let tap_x = x as i32 + tap as i32 - radius as i32;
        let capped_x = i32::min(tap_x, last_x);
        let clamped_x = i32::max(capped_x, 0) as u32;
        total += weights[tap as usize] * plane[(row_base + clamped_x) as usize];
    }

    rows[(row_base + x) as usize] = total;
}

/// Blurs each column of `rows` with `weights`, repeating the edge sample past the plane's edges.
///
/// `rows` is the output of [pass_guide_rows].
#[cube(launch_unchecked)]
pub fn pass_guide_cols(
    rows: &[f32],
    weights: &[f32],
    guide: &mut [f32],
    width: u32,
    height: u32,
    #[comptime] radius: u32,
) {
    let x = ABSOLUTE_POS_X;
    let y = ABSOLUTE_POS_Y;

    if x >= width || y >= height {
        terminate!();
    }

    let taps = comptime!(2 * radius + 1);
    let last_y = height as i32 - 1;
    let mut total = 0.0f32;

    for tap in 0..taps {
        let tap_y = y as i32 + tap as i32 - radius as i32;
        let capped_y = i32::min(tap_y, last_y);
        let clamped_y = i32::max(capped_y, 0) as u32;
        total += weights[tap as usize] * rows[(clamped_y * width + x) as usize];
    }

    guide[(y * width + x) as usize] = total;
}
