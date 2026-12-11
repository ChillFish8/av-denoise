#![expect(dead_code, reason = "no kernel uses every helper")]

use core::ops::Sub;

use crate::helpers::{fadd_unfused, fexp, ffma, fmax, read_unchecked, write_unchecked};

/// One pixel's channel samples. The second lane is 0 when a frame holds one channel.
#[derive(Copy, Clone)]
pub(crate) struct Line {
    /// The first channel, luma or Cb.
    pub first: f32,
    /// The second channel, Cr.
    pub second: f32,
}

impl Sub for Line {
    type Output = Line;

    #[inline(always)]
    fn sub(self, other: Line) -> Line {
        Line {
            first: self.first - other.first,
            second: self.second - other.second,
        }
    }
}

/// A pixel with its forward and backward neighbours and their weights.
///
/// The forward neighbour sits at the pixel plus the offset in `frame_fwd`, and the backward one at
/// the pixel minus the offset in `frame_bwd`.
#[derive(Copy, Clone)]
pub(crate) struct NeighbourPair {
    /// The pixel's column.
    pub x: u32,
    /// The pixel's row.
    pub y: u32,
    /// The offset's column.
    pub q_x: i32,
    /// The offset's row.
    pub q_y: i32,
    /// The ring slot of the forward neighbour.
    pub frame_fwd: u32,
    /// The ring slot of the backward neighbour.
    pub frame_bwd: u32,
    /// The forward neighbour's weight.
    pub weight_fwd: f32,
    /// The backward neighbour's weight.
    pub weight_bwd: f32,
}

/// The words of the expanded tile, the block plus `reach` pixels on every side, at `channels`
/// words per pixel.
pub(crate) const fn expanded_tile_words(block_x: u32, block_y: u32, reach: u32, channels: u32) -> u32 {
    let side_x = block_x + 2 * reach;
    let side_y = block_y + 2 * reach;

    side_x * side_y * channels
}

/// The words of one distance tile, the block plus `patch_radius` pixels on every side.
pub(crate) const fn distance_tile_words(block_x: u32, block_y: u32, patch_radius: u32) -> u32 {
    let side_x = block_x + 2 * patch_radius;
    let side_y = block_y + 2 * patch_radius;

    side_x * side_y
}

/// The words of one row sum array, one per block column on every distance tile row, or 1 when the
/// patch sums are direct.
pub(crate) const fn row_sum_words(separable: bool, block_x: u32, block_y: u32, patch_radius: u32) -> u32 {
    if !separable {
        return 1;
    }

    (block_y + 2 * patch_radius) * block_x
}

/// The workgroup words of a window kernel, its expanded tile plus one distance tile and row sum
/// array per neighbour it weighs, two for a pair kernel and one for a single kernel.
pub(crate) const fn window_shared_words(
    block_x: u32,
    block_y: u32,
    separable: bool,
    patch_radius: u32,
    reach: u32,
    channels: u32,
    pair: bool,
) -> u32 {
    let expanded = expanded_tile_words(block_x, block_y, reach, channels);
    let distance_tile = distance_tile_words(block_x, block_y, patch_radius);
    let row_sums = row_sum_words(separable, block_x, block_y, patch_radius);
    let distance_tiles = if pair { 2 } else { 1 };

    expanded + distance_tiles * (distance_tile + row_sums)
}

/// One window shape and the workgroup words its entry declares.
struct WindowWordsCase {
    /// The workgroup width in threads.
    block_x: u32,
    /// The workgroup height in threads.
    block_y: u32,
    /// Whether the patch sums are separable.
    separable: bool,
    /// The bucket's largest patch radius.
    patch_radius: u32,
    /// The bucket's largest patch radius plus search radius.
    reach: u32,
    /// The interleaved channels per pixel.
    channels: u32,
    /// Whether the kernel weighs a forward and backward neighbour pair.
    pair: bool,
    /// The expected workgroup words.
    words: u32,
}

/// Window shapes with their workgroup words, row for row the table the host's bucket tests check.
const WINDOW_WORDS_TABLE: [WindowWordsCase; 5] = [
    WindowWordsCase {
        block_x: 32,
        block_y: 8,
        separable: false,
        patch_radius: 4,
        reach: 6,
        channels: 1,
        pair: true,
        words: 2162,
    },
    WindowWordsCase {
        block_x: 32,
        block_y: 8,
        separable: false,
        patch_radius: 4,
        reach: 6,
        channels: 2,
        pair: true,
        words: 3042,
    },
    WindowWordsCase {
        block_x: 32,
        block_y: 8,
        separable: true,
        patch_radius: 4,
        reach: 6,
        channels: 1,
        pair: true,
        words: 3184,
    },
    WindowWordsCase {
        block_x: 32,
        block_y: 16,
        separable: true,
        patch_radius: 8,
        reach: 16,
        channels: 2,
        pair: true,
        words: 11264,
    },
    WindowWordsCase {
        block_x: 32,
        block_y: 8,
        separable: false,
        patch_radius: 4,
        reach: 6,
        channels: 1,
        pair: false,
        words: 1521,
    },
];

const _: () = {
    let mut index = 0;
    while index < WINDOW_WORDS_TABLE.len() {
        let case = &WINDOW_WORDS_TABLE[index];
        let words = window_shared_words(
            case.block_x,
            case.block_y,
            case.separable,
            case.patch_radius,
            case.reach,
            case.channels,
            case.pair,
        );
        assert!(
            words == case.words,
            "a window shape's workgroup words differ from the host's table"
        );
        index += 1;
    }
};

/// Clamps `value` to a position between 0 and `limit - 1`.
#[inline(always)]
pub(crate) fn clamp_coord(value: i32, limit: u32) -> u32 {
    let mut result = value as u32;
    if value < 0 {
        result = 0;
    } else if value >= limit as i32 {
        result = limit - 1;
    }

    result
}

/// Reads the pixel at `x`, `y` of slot `frame` in an interleaved ring of `CH` channels.
///
/// `x` must be below `width` and `y` below `height`.
#[inline(always)]
pub(crate) fn read_line<const CH: u32>(
    frames: &[f32],
    x: u32,
    y: u32,
    frame: u32,
    width: u32,
    height: u32,
) -> Line {
    let pixel = (frame * height + y) * width + x;
    let first_word = pixel * CH;

    let first = read_unchecked(frames, first_word);
    let mut second = 0.0;
    if CH == 2 {
        second = read_unchecked(frames, first_word + 1);
    }

    Line { first, second }
}

/// Reads the pixel at `x`, `y` of slot `frame`, with both coordinates clamped to the frame edges.
#[inline(always)]
pub(crate) fn read_clamped_line<const CH: u32>(
    frames: &[f32],
    x: i32,
    y: i32,
    frame: u32,
    width: u32,
    height: u32,
) -> Line {
    let clamped_x = clamp_coord(x, width);
    let clamped_y = clamp_coord(y, height);

    read_line::<CH>(frames, clamped_x, clamped_y, frame, width, height)
}

/// Reads the pixel at `x`, `y` of slot `frame`, clamped to the frame edges unless `interior`.
///
/// `interior` must only be set when `x` and `y` lie inside the frame.
#[inline(always)]
pub(crate) fn read_neighbour<const CH: u32>(
    frames: &[f32],
    x: i32,
    y: i32,
    frame: u32,
    interior: bool,
    width: u32,
    height: u32,
) -> Line {
    if interior {
        return read_line::<CH>(frames, x as u32, y as u32, frame, width, height);
    }

    read_clamped_line::<CH>(frames, x, y, frame, width, height)
}

/// The channel-scaled sum of the squares of the first `CH` lanes of `diff`.
///
/// Luma is `d * (d * 3)` and chroma is `fma(a, a, b * b) * 1.5`, the shapes RADV gives CubeCL.
#[inline(always)]
pub(crate) fn scaled_sum_sq<const CH: u32>(diff: Line) -> f32 {
    let scale = channel_scale::<CH>();

    if CH == 1 {
        let scaled = ffma(diff.first, scale, 0.0);
        return ffma(diff.first, scaled, 0.0);
    }

    let second_sq = ffma(diff.second, diff.second, 0.0);
    let sum = ffma(diff.first, diff.first, second_sq);
    ffma(sum, scale, 0.0)
}

/// The per-channel distance scale, 3 for luma and 1.5 for chroma.
///
/// Scaling this way lets both channel modes share one `h2_inv_norm`.
#[inline(always)]
pub(crate) fn channel_scale<const CH: u32>() -> f32 {
    let mut scale = 1.5;
    if CH == 1 {
        scale = 3.0;
    }

    scale
}

/// The Welsch weight of a patch distance `sum` once the expected `noise_offset` is taken off.
///
/// The offset is the distance two noisy copies of the same content show, so a good match is not
/// penalised for its noise.
#[inline(always)]
pub(crate) fn welsch_weight(sum: f32, h2_inv_norm: f32, noise_offset: f32) -> f32 {
    let excess = fmax(sum - noise_offset, 0.0);
    let exponent = -excess * h2_inv_norm;

    fexp(exponent)
}

/// Adds a pixel's forward and backward neighbours, scaled by their weights, into the running sums.
///
/// Both neighbours read clamped pixels when either one lies past the frame edges. With
/// `add_in_turn` the weight sum adds the forward weight and then the backward weight, otherwise it
/// adds their pair sum.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, the pair or a frame size"
)]
#[inline(always)]
pub(crate) fn accumulate_pair<const CH: u32>(
    input: &[f32],
    accum: &mut [f32],
    weight_sum: &mut [f32],
    max_weight: &mut [f32],
    pair: NeighbourPair,
    add_in_turn: bool,
    width: u32,
    height: u32,
) {
    let fwd_x = pair.x as i32 + pair.q_x;
    let fwd_y = pair.y as i32 + pair.q_y;
    let bwd_x = pair.x as i32 - pair.q_x;
    let bwd_y = pair.y as i32 - pair.q_y;
    let fwd_inside = (fwd_x >= 0) & (fwd_x < width as i32) & (fwd_y >= 0) & (fwd_y < height as i32);
    let bwd_inside = (bwd_x >= 0) & (bwd_x < width as i32) & (bwd_y >= 0) & (bwd_y < height as i32);
    let interior = fwd_inside & bwd_inside;

    let fwd_pixel = read_neighbour::<CH>(input, fwd_x, fwd_y, pair.frame_fwd, interior, width, height);
    let bwd_pixel = read_neighbour::<CH>(input, bwd_x, bwd_y, pair.frame_bwd, interior, width, height);

    let pixel = pair.y * width + pair.x;
    let current_max = read_unchecked(max_weight, pixel);
    let pair_max = fmax(pair.weight_fwd, pair.weight_bwd);
    let new_max = fmax(pair_max, current_max);
    write_unchecked(max_weight, pixel, new_max);

    let first_word = pixel * CH;
    let current_first = read_unchecked(accum, first_word);
    let fwd_first = ffma(fwd_pixel.first, pair.weight_fwd, current_first);
    let sum_first = ffma(bwd_pixel.first, pair.weight_bwd, fwd_first);
    write_unchecked(accum, first_word, sum_first);

    if CH == 2 {
        let current_second = read_unchecked(accum, first_word + 1);
        let fwd_second = ffma(fwd_pixel.second, pair.weight_fwd, current_second);
        let sum_second = ffma(bwd_pixel.second, pair.weight_bwd, fwd_second);
        write_unchecked(accum, first_word + 1, sum_second);
    }

    let current_sum = read_unchecked(weight_sum, pixel);
    let new_sum = if add_in_turn {
        let fwd_sum = fadd_unfused(current_sum, pair.weight_fwd);
        fadd_unfused(fwd_sum, pair.weight_bwd)
    } else {
        let pair_sum = fadd_unfused(pair.weight_fwd, pair.weight_bwd);
        fadd_unfused(current_sum, pair_sum)
    };
    write_unchecked(weight_sum, pixel, new_sum);
}
