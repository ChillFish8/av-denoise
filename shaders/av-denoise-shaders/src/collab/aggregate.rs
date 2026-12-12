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
    to_i32_fast,
    unroll,
    write_unchecked,
};

/// The words of one [collab_scatter_probe] patch record, its x, y, frame slot and weight bits.
pub const SCATTER_PROBE_PATCH_WORDS: u32 = 4;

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
}

/// Zeroes `pixels` pixels of both accumulators, starting `frame_offset` pixels in.
///
/// The `accum` region is `pixels * channels` words and the `wsum` region is `pixels` words.
/// Threads stride by `total_threads`, so a grid capped at the workgroup limit still covers it.
#[cfg(feature = "core")]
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
    let words = pixels * channels;
    let first = global_id.x;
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
}

/// Writes `accum / weight` for one region of the accumulators into `output`, then zeroes the
/// region's `accum`.
///
/// A pixel's weight gathers every patch origin within 7 pixels up and left of it from `wsum`,
/// through the `kaiser` tap at its offset. `wsum` is left as it is, since neighbouring pixels read
/// the same origins. A zero weight returns the accumulator untouched rather than a NaN. `output`
/// is one frame, `channels` words per pixel.
#[cfg(feature = "core")]
#[spirv(compute(threads(32, 8)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
#[expect(
    clippy::absurd_extreme_comparisons,
    reason = "the unrolled row and column 0 keep CubeCL's comparison"
)]
pub fn collab_normalise(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &NormaliseParams,
    #[spirv(spec_constant(id = 0))] width: u32,
    #[spirv(spec_constant(id = 1))] height: u32,
    #[spirv(spec_constant(id = 2))] channels: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] accum: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] wsum: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] kaiser: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] output: &mut [f32],
) {
    let x = global_id.x;
    let y = global_id.y;
    let outside = (x >= width) | (y >= height);
    if outside {
        return;
    }

    let frame_offset = params.frame_offset;
    let local_pixel = y * width + x;
    let pixel = frame_offset + local_pixel;

    let mut weight_total = 0.0_f32;
    unroll!(ROW in 0..8 => {
        if y >= ROW {
            let line = frame_offset + (y - ROW) * width;
            let tap_row = read_unchecked(kaiser, ROW);

            unroll!(COL in 0..8 => {
                if x >= COL {
                    let origin_weight = read_unchecked(wsum, line + x - COL);
                    let tap_col = read_unchecked(kaiser, COL);
                    let tap = tap_row * tap_col;
                    let origin = origin_weight as f32;
                    weight_total = ffma(origin, tap, weight_total);
                }
            });
        }
    });

    let has_weight = weight_total != 0.0;
    let accum_start = pixel * channels;
    let output_start = local_pixel * channels;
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
#[cfg(feature = "core")]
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
