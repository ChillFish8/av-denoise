use spirv_std::arch::IndexUnchecked;
use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{ACCUM_CLAMP, PATCH_AREA, WEIGHT_CLAMP, WEIGHT_GAIN};
use crate::helpers::{
    atomic_add_relaxed_i32,
    clamp_fast,
    ffma,
    fround,
    read_unchecked,
    sync_cube,
    to_i32_fast,
    udiv_unchecked,
    unroll,
    write_unchecked,
};

/// The words of one [collab_scatter_probe] patch record, its x, y, frame slot and weight bits.
pub const SCATTER_PROBE_PATCH_WORDS: u32 = 4;

/// Columns covered by one [collab_normalise] workgroup.
const NORMALISE_BLOCK_X: u32 = 32;

/// Rows covered by one [collab_normalise] workgroup.
const NORMALISE_BLOCK_Y: u32 = 8;

/// Threads in one [collab_normalise] workgroup.
const NORMALISE_THREADS: u32 = NORMALISE_BLOCK_X * NORMALISE_BLOCK_Y;

/// Halo pixels up and left of a workgroup needed by the 8x8 window.
const NORMALISE_HALO: u32 = 7;

/// Columns of the staged `wsum` tile.
const TILE_COLS: u32 = NORMALISE_BLOCK_X + NORMALISE_HALO;

/// Rows of the staged `wsum` tile.
const TILE_ROWS: u32 = NORMALISE_BLOCK_Y + NORMALISE_HALO;

/// Row stride of the staged `wsum` tile, padded to avoid bank conflicts.
const TILE_STRIDE: u32 = 40;

/// Active entries in the staged `wsum` tile.
const TILE_ELEMENTS: u32 = TILE_COLS * TILE_ROWS;

/// Total floats in the staged `wsum` workgroup array.
const TILE_LEN: usize = (TILE_STRIDE * TILE_ROWS) as usize;

/// Where one member patch lands in the accumulators.
#[derive(Copy, Clone)]
pub(crate) struct ScatterTarget {
    /// The patch's left column in pixels.
    pub(crate) patch_x: u32,
    /// The patch's top row in pixels.
    pub(crate) patch_y: u32,
    /// The ring region the patch's frame accumulates in.
    pub(crate) frame_slot: u32,
}

/// The shape of the accumulator ring a patch scatters into.
#[derive(Copy, Clone)]
pub(crate) struct AccumLayout {
    /// The frame width in pixels.
    pub(crate) width: u32,
    /// The channels of one pixel.
    pub(crate) channels: u32,
    /// The pixels of one ring region.
    pub(crate) frame_pixels: u32,
    /// The fixed-point scale of `accum`. `wsum` counts at [WEIGHT_GAIN] times it.
    pub(crate) accum_scale: f32,
}

/// Converts one weighted value into fixed point at `scale`.
///
/// It rounds rather than truncates, because filtered values are never negative and truncation
/// would pull the weighted mean toward black where weights are smallest.
#[inline(always)]
pub(crate) fn to_fixed(value: f32, scale: f32) -> i32 {
    let clamped = clamp_fast(value, -ACCUM_CLAMP, ACCUM_CLAMP);
    let scaled = clamped * scale;
    let rounded = fround(scaled);
    to_i32_fast(rounded)
}

/// Converts one group weight into `wsum`'s fixed point, at [WEIGHT_GAIN] times `scale`.
#[inline(always)]
pub(crate) fn to_fixed_weight(weight: f32, scale: f32) -> i32 {
    let clamped = clamp_fast(weight, 0.0, WEIGHT_CLAMP);
    let scaled = clamped * scale;
    let gained = scaled * WEIGHT_GAIN;
    let rounded = fround(gained);
    to_i32_fast(rounded)
}

/// Adds this thread's pixel of one filtered patch to the accumulators.
///
/// `row` and `col` select the pixel within the 8x8 patch. `kaiser` holds the window's 8 taps,
/// which scale the value and the weight alike.
///
/// `wsum` holds one weight per patch, at its origin. The column-0 thread adds it when
/// `write_weight` is set.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, a value or a layout the kernel already holds"
)]
pub(crate) fn scatter_patch(
    accum: &mut [i32],
    wsum: &mut [i32],
    kaiser: &[f32],
    value: f32,
    weight: f32,
    target: ScatterTarget,
    row: u32,
    col: u32,
    write_weight: bool,
    channel: u32,
    layout: AccumLayout,
) {
    let tap_row = read_unchecked(kaiser, row);
    let tap_col = read_unchecked(kaiser, col);
    let window = tap_row * tap_col;
    scatter_patch_windowed(
        accum,
        wsum,
        window,
        value,
        weight,
        target,
        row,
        col,
        write_weight,
        channel,
        layout,
    );
}

/// Adds this thread's pixel of one filtered patch to the accumulators with a precomputed `window`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer, a value or a layout the kernel already holds"
)]
pub(crate) fn scatter_patch_windowed(
    accum: &mut [i32],
    wsum: &mut [i32],
    window: f32,
    value: f32,
    weight: f32,
    target: ScatterTarget,
    row: u32,
    col: u32,
    write_weight: bool,
    channel: u32,
    layout: AccumLayout,
) {
    let line = target.patch_y + row;
    let local_pixel = line * layout.width + target.patch_x + col;
    let region = target.frame_slot * layout.frame_pixels;
    let pixel = region + local_pixel;

    let windowed_weight = weight * window;
    let weighted = value * windowed_weight;
    let accum_fixed = to_fixed(weighted, layout.accum_scale);

    let accum_index = pixel * layout.channels + channel;
    add_word(accum, accum_index, accum_fixed);

    let writes_weight = write_weight & (col == 0);
    if writes_weight {
        let origin_line = target.patch_y * layout.width;
        let origin = region + origin_line + target.patch_x;
        let weight_fixed = to_fixed_weight(weight, layout.accum_scale);
        add_word(wsum, origin, weight_fixed);
    }
}

/// Atomically adds `value` to word `index` of `words`.
#[inline(always)]
fn add_word(words: &mut [i32], index: u32, value: i32) {
    // SAFETY: every patch the caller scatters lies inside the ring regions the host binds.
    let target = unsafe { words.index_unchecked_mut(index as usize) };
    atomic_add_relaxed_i32(target, value);
}

/// Push constants for [collab_zero_accum].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ZeroAccumParams {
    /// The first pixel of the cleared region.
    pub frame_offset: u32,
    /// Non-zero to zero only `wsum`, leaving `accum` untouched.
    pub wsum_only: u32,
}

/// Zeroes `pixels` pixels of both accumulators, starting `frame_offset` pixels in.
///
/// The `accum` region is `pixels * channels` words and the `wsum` region is `pixels` words.
/// When `wsum_only` is non-zero, only `wsum` is cleared. Threads stride by `total_threads`, so a
/// grid capped at the workgroup limit still covers it.
#[cfg(feature = "core-collab")]
#[spirv(compute(threads(256)))]
pub fn collab_zero_accum(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &ZeroAccumParams,
    #[spirv(spec_constant(id = 0))] pixels: u32,
    #[spirv(spec_constant(id = 1))] channels: u32,
    #[spirv(spec_constant(id = 2))] total_threads: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] accum: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] wsum: &mut [i32],
) {
    let first = global_id.x;
    if params.wsum_only != 0 {
        if first >= pixels {
            return;
        }

        let mut index = first;
        loop {
            let wsum_index = params.frame_offset + index;
            write_unchecked(wsum, wsum_index, 0);

            index += total_threads;
            if index >= pixels {
                break;
            }
        }

        return;
    }

    let words = pixels * channels;
    if first >= words {
        return;
    }

    let accum_start = params.frame_offset * channels;
    let mut index = first;
    loop {
        let accum_index = accum_start + index;
        write_unchecked(accum, accum_index, 0);

        if index < pixels {
            let wsum_index = params.frame_offset + index;
            write_unchecked(wsum, wsum_index, 0);
        }

        index += total_threads;
        if index >= words {
            break;
        }
    }
}

/// Push constants for [collab_normalise].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NormaliseParams {
    /// The first pixel of the region read.
    pub frame_offset: u32,
    /// Starting `f32` element index in `output` (`0` for standalone frames, `slot * frame_elems` for ring slots).
    pub output_offset_elems: u32,
}

/// Writes `accum / weight` for one region of the accumulators into `output`, then zeroes the
/// region's `accum`.
///
/// The workgroup stages the surrounding patch origins from `wsum` into workgroup memory before any
/// out-of-bounds thread returns, then gathers each pixel's 8x8 window weight using register-cached
/// `kaiser` taps. `wsum` is left untouched. A zero weight returns the accumulator untouched rather
/// than a NaN. `output` is one frame, `channels` words per pixel.
#[cfg(feature = "core-collab")]
#[spirv(compute(threads(32, 8)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin, workgroup memory or a spec constant"
)]
pub fn collab_normalise(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(local_invocation_index)] tid: u32,
    #[spirv(push_constant)] params: &NormaliseParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] accum: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] wsum: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] kaiser: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
    #[spirv(workgroup)] tile_wsum: &mut [f32; TILE_LEN],
) {
    let frame_offset = params.frame_offset;
    let base_x = workgroup_id.x * NORMALISE_BLOCK_X;
    let base_y = workgroup_id.y * NORMALISE_BLOCK_Y;

    unroll!(STEP in 0..3 => {
        let flat = tid + STEP * NORMALISE_THREADS;
        if flat < TILE_ELEMENTS {
            let tile_y = udiv_unchecked(flat, TILE_COLS);
            let tile_x = flat - tile_y * TILE_COLS;
            let origin_x = (base_x + tile_x).wrapping_sub(NORMALISE_HALO);
            let origin_y = (base_y + tile_y).wrapping_sub(NORMALISE_HALO);
            let in_bounds = (origin_x < width) & (origin_y < height);

            let mut origin = 0.0_f32;
            if in_bounds {
                let wsum_index = frame_offset + origin_y * width + origin_x;
                let origin_weight = read_unchecked(wsum, wsum_index);
                origin = origin_weight as f32;
            }

            let tile_index = tile_y * TILE_STRIDE + tile_x;
            write_unchecked(tile_wsum, tile_index, origin);
        }
    });

    sync_cube();

    let x = global_id.x;
    let y = global_id.y;
    let outside = (x >= width) | (y >= height);
    if outside {
        return;
    }

    let mut taps = [0.0_f32; 8];
    unroll!(TAP in 0..8 => {
        let tap_value = read_unchecked(kaiser, TAP);
        taps[TAP as usize] = tap_value;
    });

    let origin_row = local_id.y + NORMALISE_HALO;
    let origin_col = local_id.x + NORMALISE_HALO;
    let mut weight_total = 0.0_f32;
    unroll!(ROW in 0..8 => {
        let row_base = (origin_row - ROW) * TILE_STRIDE;
        let tap_row = taps[ROW as usize];

        unroll!(COL in 0..8 => {
            let tile_col = origin_col - COL;
            let tile_index = row_base + tile_col;
            let origin = read_unchecked(tile_wsum, tile_index);
            let tap_col = taps[COL as usize];
            let tap = tap_row * tap_col;
            weight_total = ffma(origin, tap, weight_total);
        });
    });

    let local_pixel = y * width + x;
    let pixel = frame_offset + local_pixel;
    let has_weight = weight_total != 0.0;
    let accum_start = pixel * channels;
    let output_start = params.output_offset_elems + local_pixel * channels;
    unroll!(CHANNEL in 0..2 => {
        if CHANNEL < channels {
            let accumulated_fixed = read_unchecked(accum, accum_start + CHANNEL);
            let accumulated = accumulated_fixed as f32;
            let mut value = accumulated;
            if has_weight {
                let gained = accumulated * WEIGHT_GAIN;
                value = gained / weight_total;
            }

            write_unchecked(output, output_start + CHANNEL, value);
        }
    });

    unroll!(CHANNEL in 0..2 => {
        if CHANNEL < channels {
            write_unchecked(accum, accum_start + CHANNEL, 0);
        }
    });
}

/// Push constants for [collab_scatter_probe].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ScatterProbeParams {
    /// The fixed-point scale of `accum`.
    pub accum_scale: f32,
}

/// Scatters one member patch per workgroup into the accumulators with [scatter_patch], for tests.
///
/// `patches` holds [SCATTER_PROBE_PATCH_WORDS] words per patch. `values` holds each patch's 64
/// pixels per channel, channel by channel. Only the first channel's row 0 writes the weight, as the
/// filter does.
#[cfg(feature = "core-collab")]
#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn collab_scatter_probe(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_index)] tid: u32,
    #[spirv(push_constant)] params: &ScatterProbeParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] channels: u32,
    #[spirv(spec_constant(id = 2))] frame_pixels: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] patches: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] values: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] kaiser: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] accum: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] wsum: &mut [i32],
) {
    let patch = workgroup_id.x;
    let record = patch * SCATTER_PROBE_PATCH_WORDS;
    let patch_x = read_unchecked(patches, record);
    let patch_y = read_unchecked(patches, record + 1);
    let frame_slot = read_unchecked(patches, record + 2);
    let weight_bits = read_unchecked(patches, record + 3);
    let weight = f32::from_bits(weight_bits);

    let target = ScatterTarget {
        patch_x,
        patch_y,
        frame_slot,
    };
    let layout = AccumLayout {
        width,
        channels,
        frame_pixels,
        accum_scale: params.accum_scale,
    };
    let row = tid >> 3;
    let col = tid & 7;
    let first_row = row == 0;

    unroll!(CHANNEL in 0..2 => {
        if CHANNEL < channels {
            let value_index = (patch * channels + CHANNEL) * PATCH_AREA + tid;
            let value = read_unchecked(values, value_index);
            let write_weight = first_row & (CHANNEL == 0);
            scatter_patch(accum, wsum, kaiser, value, weight, target, row, col, write_weight, CHANNEL, layout);
        }
    });
}
