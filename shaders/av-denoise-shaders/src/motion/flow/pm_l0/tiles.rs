#[cfg(target_arch = "spirv")]
use super::{
    CURR_TILE_ROW_WORDS,
    CURR_TILE_SIDE,
    CURR_TILE_U32_WORDS,
    PATCH_SIDE,
    PREV_TILE_ROW_WORDS_8X8,
    PREV_TILE_SIDE_8X8,
};
use super::{L0BlockCtx, PREV_TILE_LEN_8X8};
use crate::helpers::read_unchecked;
#[cfg(target_arch = "spirv")]
use crate::helpers::{sclamp, write_unchecked};
use crate::motion::flow::read_l0_unorm16_raw;

/// Unpacks one `u16` sample (in `0..=65_535`) from a `u32`-packed LDS tile row.
#[inline(always)]
pub(super) fn read_packed_u16<const N: usize>(tile: &[u32; N], row_base: u32, x_with_parity: u32) -> u32 {
    let word = read_unchecked(tile, row_base + (x_with_parity >> 1));
    (word >> ((x_with_parity & 1) * 16)) & 0xFFFF
}

/// Reads one raw `u16` sample from `prev_l0` (when `dir == 0`) or `curr_l0` (when `dir != 0`).
#[inline(always)]
fn read_src_raw(
    dir: u32,
    prev_l0: &[u32],
    curr_l0: &[u32],
    row_words: u32,
    sx: u32,
    sy: u32,
) -> u32 {
    if dir == 0 {
        read_l0_unorm16_raw(prev_l0, row_words, sx, sy)
    } else {
        read_l0_unorm16_raw(curr_l0, row_words, sx, sy)
    }
}

/// Reads one raw `u16` sample from `curr_l0` (when `dir == 0`) or `prev_l0` (when `dir != 0`).
#[inline(always)]
fn read_dst_raw(
    dir: u32,
    prev_l0: &[u32],
    curr_l0: &[u32],
    row_words: u32,
    sx: u32,
    sy: u32,
) -> u32 {
    if dir == 0 {
        read_l0_unorm16_raw(curr_l0, row_words, sx, sy)
    } else {
        read_l0_unorm16_raw(prev_l0, row_words, sx, sy)
    }
}

/// Cooperatively loads the 42x42 `prev_l0` tile into a packed 42x22 `u32` LDS array for an 8x8
/// workgroup, returning the horizontal pixel parity (`1` on interior fast path, `0` on border).
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "cooperative tile loader takes tile buffer, plane buffers, and origin coordinates"
)]
pub(super) fn load_prev_tile_8x8(
    prev_tile: &mut [u32; PREV_TILE_LEN_8X8 as usize],
    local_idx: u32,
    dir: u32,
    row_words: u32,
    l0_max_x: i32,
    l0_max_y: i32,
    tile_origin_x: i32,
    tile_origin_y: i32,
    prev_l0: &[u32],
    curr_l0: &[u32],
) -> u32 {
    if tile_origin_x >= 0 && tile_origin_x + (PREV_TILE_SIDE_8X8 as i32 - 1) <= l0_max_x {
        let base_word_x = (tile_origin_x as u32) >> 1;
        let mut idx = local_idx;
        while idx < PREV_TILE_LEN_8X8 {
            let ty = idx / PREV_TILE_ROW_WORDS_8X8;
            let wx = idx - ty * PREV_TILE_ROW_WORDS_8X8;
            let sy = sclamp(tile_origin_y + ty as i32, 0, l0_max_y) as u32;
            let word_idx = sy * row_words + base_word_x + wx;
            let word = if dir == 0 {
                read_unchecked(prev_l0, word_idx)
            } else {
                read_unchecked(curr_l0, word_idx)
            };
            write_unchecked(prev_tile, idx, word);
            idx += 64;
        }

        return (tile_origin_x as u32) & 1;
    }

    const HALF_W: u32 = PREV_TILE_SIDE_8X8 / 2;
    const BORDER_PAIRS: u32 = PREV_TILE_SIDE_8X8 * HALF_W;
    let mut idx = local_idx;
    while idx < BORDER_PAIRS {
        let ty = idx / HALF_W;
        let wx = idx - ty * HALF_W;
        let tx0 = (wx << 1) as i32;
        let sx0 = sclamp(tile_origin_x + tx0, 0, l0_max_x) as u32;
        let sx1 = sclamp(tile_origin_x + tx0 + 1, 0, l0_max_x) as u32;
        let sy = sclamp(tile_origin_y + ty as i32, 0, l0_max_y) as u32;
        let lo = read_src_raw(dir, prev_l0, curr_l0, row_words, sx0, sy);
        let hi = read_src_raw(dir, prev_l0, curr_l0, row_words, sx1, sy);
        write_unchecked(prev_tile, ty * PREV_TILE_ROW_WORDS_8X8 + wx, lo | (hi << 16));
        idx += 64;
    }

    0
}

/// Cooperatively loads the 14-row `prev_l0` strip for a subgroup workgroup into packed `u32` LDS,
/// returning the horizontal pixel parity (`1` on interior fast path, `0` on border).
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "cooperative strip loader takes tile buffer, plane buffers, and origin coordinates"
)]
pub(super) fn load_prev_strip_u32<
    const TILE_WORDS: usize,
    const STRIP_W: u32,
    const STRIP_ROW_WORDS: u32,
    const THREADS: u32,
>(
    tile: &mut [u32; TILE_WORDS],
    local_idx: u32,
    dir: u32,
    row_words: u32,
    l0_max_x: i32,
    l0_max_y: i32,
    strip_origin_x: i32,
    strip_origin_y: i32,
    prev_l0: &[u32],
    curr_l0: &[u32],
) -> u32 {
    if strip_origin_x >= 0 && strip_origin_x + (STRIP_W as i32 - 1) <= l0_max_x {
        let base_word_x = (strip_origin_x as u32) >> 1;
        let total_words = PATCH_SIDE * STRIP_ROW_WORDS;
        let mut idx = local_idx;
        while idx < total_words {
            let ty = idx / STRIP_ROW_WORDS;
            let wx = idx - ty * STRIP_ROW_WORDS;
            let sy = sclamp(strip_origin_y + ty as i32, 0, l0_max_y) as u32;
            let word_idx = sy * row_words + base_word_x + wx;
            let word = if dir == 0 {
                read_unchecked(prev_l0, word_idx)
            } else {
                read_unchecked(curr_l0, word_idx)
            };
            write_unchecked(tile, idx, word);
            idx += THREADS;
        }

        return (strip_origin_x as u32) & 1;
    }

    let half_w = STRIP_W >> 1;
    let border_pairs = PATCH_SIDE * half_w;
    let mut idx = local_idx;
    while idx < border_pairs {
        let ty = idx / half_w;
        let wx = idx - ty * half_w;
        let tx0 = (wx << 1) as i32;
        let sx0 = sclamp(strip_origin_x + tx0, 0, l0_max_x) as u32;
        let sx1 = sclamp(strip_origin_x + tx0 + 1, 0, l0_max_x) as u32;
        let sy = sclamp(strip_origin_y + ty as i32, 0, l0_max_y) as u32;
        let lo = read_src_raw(dir, prev_l0, curr_l0, row_words, sx0, sy);
        let hi = read_src_raw(dir, prev_l0, curr_l0, row_words, sx1, sy);
        write_unchecked(tile, ty * STRIP_ROW_WORDS + wx, lo | (hi << 16));
        idx += THREADS;
    }

    0
}

/// Cooperatively loads a per-block 20x20 target `L0` tile into 20x11 packed `u32` words, returning
/// the horizontal pixel parity (`tile_origin_x & 1` on interior fast path, `0` on border).
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "cooperative tile loader takes tile buffer, plane buffers, and anchor coordinates"
)]
pub(super) fn load_curr_tile_20x11<const TILE_WORDS: usize>(
    tile: &mut [u32; TILE_WORDS],
    tile_base_offset: u32,
    lane: u32,
    lane_stride: u32,
    ctx: L0BlockCtx,
    prev_l0: &[u32],
    curr_l0: &[u32],
    tile_origin_x: i32,
    tile_origin_y: i32,
) -> u32 {
    if tile_origin_x >= 0 && tile_origin_x + (CURR_TILE_SIDE as i32 - 1) <= ctx.max_x {
        let base_word_x = (tile_origin_x as u32) >> 1;
        let tile_parity = (tile_origin_x as u32) & 1;

        if tile_parity != 0 {
            let mut idx = lane;
            while idx < CURR_TILE_U32_WORDS {
                let ty = idx / CURR_TILE_ROW_WORDS;
                let wx = idx - ty * CURR_TILE_ROW_WORDS;
                let sy = sclamp(tile_origin_y + ty as i32, 0, ctx.max_y) as u32;
                let word_idx = sy * ctx.row_words + base_word_x + wx;
                let word = if ctx.dir == 0 {
                    read_unchecked(curr_l0, word_idx)
                } else {
                    read_unchecked(prev_l0, word_idx)
                };
                write_unchecked(tile, tile_base_offset + idx, word);
                idx += lane_stride;
            }
        } else {
            const EVEN_WORDS: u32 = CURR_TILE_SIDE * 10;
            let mut idx = lane;
            while idx < EVEN_WORDS {
                let ty = idx / 10;
                let wx = idx - ty * 10;
                let sy = sclamp(tile_origin_y + ty as i32, 0, ctx.max_y) as u32;
                let word_idx = sy * ctx.row_words + base_word_x + wx;
                let word = if ctx.dir == 0 {
                    read_unchecked(curr_l0, word_idx)
                } else {
                    read_unchecked(prev_l0, word_idx)
                };
                write_unchecked(tile, tile_base_offset + ty * CURR_TILE_ROW_WORDS + wx, word);
                idx += lane_stride;
            }
        }

        return tile_parity;
    }

    const BORDER_PAIRS: u32 = CURR_TILE_SIDE * 10;
    let mut idx = lane;
    while idx < BORDER_PAIRS {
        let ty = idx / 10;
        let wx = idx - ty * 10;
        let tx0 = (wx << 1) as i32;
        let sx0 = sclamp(tile_origin_x + tx0, 0, ctx.max_x) as u32;
        let sx1 = sclamp(tile_origin_x + tx0 + 1, 0, ctx.max_x) as u32;
        let sy = sclamp(tile_origin_y + ty as i32, 0, ctx.max_y) as u32;
        let lo = read_dst_raw(ctx.dir, prev_l0, curr_l0, ctx.row_words, sx0, sy);
        let hi = read_dst_raw(ctx.dir, prev_l0, curr_l0, ctx.row_words, sx1, sy);
        write_unchecked(
            tile,
            tile_base_offset + ty * CURR_TILE_ROW_WORDS + wx,
            lo | (hi << 16),
        );
        idx += lane_stride;
    }

    0
}

/// Cooperatively loads a workgroup-shared target `L0` strip of dimensions `strip_w x strip_h` into
/// packed `u32` LDS, returning `(strip_row_words, strip_parity)`.
#[spirv_std::macros::gpu_only]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "cooperative strip loader takes tile buffer, plane buffers, dimensions, and origin"
)]
pub(super) fn load_curr_shared_strip<const TILE_WORDS: usize, const THREADS: u32>(
    tile: &mut [u32; TILE_WORDS],
    local_idx: u32,
    dir: u32,
    row_words: u32,
    l0_max_x: i32,
    l0_max_y: i32,
    strip_origin_x: i32,
    strip_origin_y: i32,
    strip_w: u32,
    strip_h: u32,
    prev_l0: &[u32],
    curr_l0: &[u32],
) -> (u32, u32) {
    if strip_origin_x >= 0 && strip_origin_x + (strip_w as i32 - 1) <= l0_max_x {
        let base_word_x = (strip_origin_x as u32) >> 1;
        let strip_parity = (strip_origin_x as u32) & 1;
        let strip_row_words = (strip_w + strip_parity).div_ceil(2);
        let total_words = strip_h * strip_row_words;
        let mut idx = local_idx;
        while idx < total_words {
            let ty = idx / strip_row_words;
            let wx = idx - ty * strip_row_words;
            let sy = sclamp(strip_origin_y + ty as i32, 0, l0_max_y) as u32;
            let word_idx = sy * row_words + base_word_x + wx;
            let word = if dir == 0 {
                read_unchecked(curr_l0, word_idx)
            } else {
                read_unchecked(prev_l0, word_idx)
            };
            write_unchecked(tile, idx, word);
            idx += THREADS;
        }

        return (strip_row_words, strip_parity);
    }

    let strip_row_words = strip_w.div_ceil(2);
    let total_words = strip_h * strip_row_words;
    let mut idx = local_idx;
    while idx < total_words {
        let ty = idx / strip_row_words;
        let wx = idx - ty * strip_row_words;
        let tx0 = (wx << 1) as i32;
        let sx0 = sclamp(strip_origin_x + tx0, 0, l0_max_x) as u32;
        let sx1 = sclamp(strip_origin_x + tx0 + 1, 0, l0_max_x) as u32;
        let sy = sclamp(strip_origin_y + ty as i32, 0, l0_max_y) as u32;
        let lo = read_dst_raw(dir, prev_l0, curr_l0, row_words, sx0, sy);
        let hi = read_dst_raw(dir, prev_l0, curr_l0, row_words, sx1, sy);
        write_unchecked(tile, idx, lo | (hi << 16));
        idx += THREADS;
    }

    (strip_row_words, 0)
}
