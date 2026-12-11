use cubecl::prelude::*;

#[cfg(test)]
use crate::collab::STEP;
pub use crate::collab::constants::{
    ACCUM_CLAMP,
    WEIGHT_CLAMP,
    WEIGHT_GAIN,
    cross_frame_accum_scale,
    kaiser_window,
};
#[cfg(test)]
pub use crate::collab::constants::{ACCUM_SCALE, weight_scale, weight_scale_with_g_max};
#[cfg(test)]
use crate::collab::constants::{CROSS_FRAME_SAFETY_FACTOR, bessel_i0};
use crate::collab::{MAX_K, PATCH_AREA, PATCH_SIZE};

/// Converts one weighted value into fixed point at `scale`.
///
/// `scale` is [ACCUM_SCALE] or a [cross_frame_accum_scale] result. It rounds rather than
/// truncates, because filtered values are never negative and truncation would pull the weighted
/// mean toward black where weights are smallest.
#[cube]
pub fn to_fixed(value: f32, scale: f32) -> i32 {
    let clamped = f32::clamp(value, -ACCUM_CLAMP, ACCUM_CLAMP);
    f32::round(clamped * scale) as i32
}

/// Converts one group weight into `wsum`'s fixed point, at [WEIGHT_GAIN] times `scale`.
///
/// It rounds for the same reason as `to_fixed`.
#[cube]
pub fn to_fixed_weight(weight: f32, scale: f32) -> i32 {
    let clamped = f32::clamp(weight, 0.0f32, WEIGHT_CLAMP);
    f32::round(clamped * scale * WEIGHT_GAIN) as i32
}

/// Adds this thread's pixel of one filtered patch to the accumulators.
///
/// Each of the cube's 64 threads owns the patch pixel `tid` picks, so one call per member scatters
/// the whole patch. `kaiser` holds [kaiser_window]'s 8 taps, and eight ones disable the taper.
/// `accum` and `wsum` hold one `frame_pixels` region per frame in ring-slot order, and
/// `frame_slot` picks this member's region.
///
/// `wsum` is a patch-weight map rather than a per-pixel sum: the column-0 thread adds the patch's
/// weight once, at its origin, in the call where `write_weight` is set, and [collab_normalise] spreads
/// it over the patch through the window. That is one weight atomic per patch instead of 64. The
/// caller sets `write_weight` only for row 0 of the first channel's pass, as a comptime row test, so
/// the other rows compile no weight atomic; aggregation needs one weight per patch.
/// `accum_scale` is [ACCUM_SCALE] or a [cross_frame_accum_scale] result, and `wsum` counts at
/// [WEIGHT_GAIN] times it.
#[cube]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a buffer or comptime shape the kernel binds"
)]
pub fn scatter_patch(
    accum: &mut [Atomic<i32>],
    wsum: &mut [Atomic<i32>],
    kaiser: &[f32],
    value: f32,
    weight: f32,
    patch_x: u32,
    patch_y: u32,
    tid: u32,
    write_weight: bool,
    channel: u32,
    #[comptime] width: u32,
    #[comptime] channels: u32,
    frame_slot: u32,
    #[comptime] frame_pixels: u32,
    accum_scale: f32,
) {
    let row = tid / PATCH_SIZE;
    let col = tid % PATCH_SIZE;
    let local_pixel = (patch_y + row) * width + patch_x + col;
    let pixel = frame_slot * frame_pixels + local_pixel;

    // The window scales the value and the weight alike, so it cancels where coverage is uniform
    // and only reweights the blend where it is not.
    let window = kaiser[row as usize] * kaiser[col as usize];
    let patch_weight = weight;
    let weight = weight * window;
    let accum_fixed = to_fixed(value * weight, accum_scale);

    let accum_index = pixel * channels + channel;
    Atomic::fetch_add(&accum[accum_index as usize], accum_fixed);

    // `wsum` is a patch-weight map: one entry per patch origin, which `collab_normalise` spreads
    // over the patch through the window. One lane adds the whole patch's weight, so a patch costs
    // one weight atomic instead of 64, and the window is applied once per pixel when reading.
    if write_weight && col == 0u32 {
        let origin = frame_slot * frame_pixels + patch_y * width + patch_x;
        let weight_fixed = to_fixed_weight(patch_weight, accum_scale);
        Atomic::fetch_add(&wsum[origin as usize], weight_fixed);
    }
}

/// Zeroes `pixels` pixels of both accumulators, starting `frame_offset` pixels in.
///
/// `client.empty` memory is not zeroed, so a stream's first pass clears the whole ring with this.
/// [collab_normalise] leaves every region it reads zeroed. A later pass clears the newest region
/// with this whenever normalise has not zeroed it, as in a continuation stream.
///
/// The `accum` region is `pixels * channels` slots and `wsum`'s is `pixels`, so the weight write
/// is masked past its end. The loop is strided so the grid stays under the 65,535 workgroup limit,
/// which a 4K or 8K frame exceeds at 256 threads per block.
#[cube(launch_unchecked)]
pub fn collab_zero_accum(
    accum: &mut [Atomic<i32>],
    wsum: &mut [Atomic<i32>],
    frame_offset: u32,
    #[comptime] pixels: u32,
    #[comptime] channels: u32,
    #[comptime] total_threads: u32,
) {
    let mut idx = ABSOLUTE_POS_X;
    while idx < pixels * channels {
        Atomic::store(&accum[(frame_offset * channels + idx) as usize], 0i32);
        if idx < pixels {
            Atomic::store(&wsum[(frame_offset + idx) as usize], 0i32);
        }
        idx += total_threads;
    }
}

/// Writes `accum / weight` for one frame's region of the accumulators into `output`, then zeroes the
/// region's `accum`.
///
/// Each pixel becomes the weighted mean of every filtered patch covering it. Its weight is gathered
/// from the patch-weight map `wsum`: every patch origin within `PATCH_SIZE - 1` pixels up and left
/// covers it, through the `kaiser` taps at its offset. The fixed-point scale cancels, so only
/// [WEIGHT_GAIN] is multiplied back. `frame_offset` (in pixels) picks the region, and `output` is
/// one frame wide.
///
/// Neighbouring pixels read the same map entries, so this leaves `wsum` as it is and the caller
/// clears the region with [collab_zero_accum] once this launch has run.
///
/// The weight sum is never zero, because the references cover every pixel between one and nine
/// times and [WEIGHT_GAIN] keeps every group weight from rounding to nothing. A zero sum returns
/// the accumulator untouched rather than a NaN.
#[cube(launch_unchecked)]
pub fn collab_normalise<N: Size>(
    accum: &mut [i32],
    wsum: &[i32],
    kaiser: &[f32],
    output: &mut [Vector<f32, N>],
    frame_offset: u32,
    #[comptime] width: u32,
    #[comptime] height: u32,
    #[comptime] channels: u32,
) {
    let x = ABSOLUTE_POS_X;
    let y = ABSOLUTE_POS_Y;
    if x >= width || y >= height {
        terminate!();
    }

    let local_pixel = y * width + x;
    let pixel = frame_offset + local_pixel;

    // Every patch whose origin lies within 7 pixels up and left covers this pixel, at window tap
    // (row, col) = (y - origin_y, x - origin_x).
    let mut weight_total = 0.0f32;
    #[unroll]
    for row in 0..PATCH_SIZE {
        if y >= row {
            let line = frame_offset + (y - row) * width;
            let tap_row = kaiser[row as usize];
            #[unroll]
            for col in 0..PATCH_SIZE {
                if x >= col {
                    let origin_weight = wsum[(line + x - col) as usize];
                    weight_total += origin_weight as f32 * (tap_row * kaiser[col as usize]);
                }
            }
        }
    }

    let mut pixel_out = Vector::<f32, N>::empty();
    #[unroll]
    for channel in 0..channels {
        let accumulated = accum[(pixel * channels + channel) as usize] as f32;
        let mut value = accumulated;
        if weight_total != 0.0f32 {
            value = accumulated * WEIGHT_GAIN / weight_total;
        }
        pixel_out.insert(channel as usize, value);
    }
    output[local_pixel as usize] = pixel_out;

    // A later frame reuses this region and expects it empty. The weight map is read by the pixels
    // around each origin, so the caller zeroes it with `collab_zero_accum` once this has finished.
    #[unroll]
    for channel in 0..channels {
        accum[(pixel * channels + channel) as usize] = 0i32;
    }
}

/// Host model of how [collab_normalise] spreads the patch-weight map, for tests.
///
/// `map` holds one or more `width * height` regions of patch-origin weights. Each pixel takes every
/// origin within `PATCH_SIZE - 1` pixels up and left, through the window tap at its offset.
#[cfg(test)]
pub(crate) fn spread_weight_map(
    map: &[i32],
    width: u32,
    height: u32,
    kaiser: &[f32; PATCH_SIZE as usize],
) -> Vec<f64> {
    let (width, height) = (width as usize, height as usize);
    let pixels = width * height;
    let patch = PATCH_SIZE as usize;
    let mut spread = vec![0.0f64; map.len()];
    for (out, origins) in spread.chunks_mut(pixels).zip(map.chunks(pixels)) {
        for y in 0..height {
            for x in 0..width {
                let mut total = 0.0f64;
                for row in 0..patch.min(y + 1) {
                    for col in 0..patch.min(x + 1) {
                        let tap = kaiser[row] as f64 * kaiser[col] as f64;
                        total += origins[(y - row) * width + x - col] as f64 * tap;
                    }
                }
                out[y * width + x] = total;
            }
        }
    }
    spread
}

/// [spread_weight_map] rounded to the integer per-pixel sums the old per-pixel scatter accumulated,
/// which it matches exactly with an all-ones window (`kaiser_beta` 0).
#[cfg(test)]
pub(crate) fn expand_weight_map(
    map: &[i32],
    width: u32,
    height: u32,
    kaiser: &[f32; PATCH_SIZE as usize],
) -> Vec<i32> {
    spread_weight_map(map, width, height, kaiser)
        .into_iter()
        .map(|total| total.round() as i32)
        .collect()
}

// Recheck ACCUM_SCALE's headroom if the patch area or group size moves, since both raise the
// number of contributions one pass adds to a pixel.
const _: () = assert!(
    PATCH_AREA == 64 && MAX_K == 8,
    "recheck ACCUM_SCALE's headroom, the per-pass contribution bound moved"
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nl4d::MAX_KAISER_BETA;

    #[test]
    fn to_fixed_rounds_rather_than_truncating() {
        let rounded_up = to_fixed(0.6, 1.0);
        let rounded_down = to_fixed(0.4, 1.0);
        let negative = to_fixed(-0.6, 1.0);

        assert_eq!(rounded_up, 1);
        assert_eq!(rounded_down, 0);
        assert_eq!(negative, -1);
    }

    #[test]
    fn to_fixed_weight_resolves_finer_than_to_fixed() {
        let scale = 65_536.0f32;
        let weight = 0.3 / scale;
        let as_value = to_fixed(weight, scale);
        let as_weight = to_fixed_weight(weight, scale);

        assert_eq!(as_value, 0);
        assert_eq!(as_weight, 2);
    }

    #[test]
    fn to_fixed_weight_clamps_at_one() {
        let scale = 1_024.0f32;
        let above = to_fixed_weight(4.0, scale);
        let at_clamp = to_fixed_weight(WEIGHT_CLAMP, scale);
        let negative = to_fixed_weight(-1.0, scale);

        assert_eq!(above, at_clamp);
        assert_eq!(negative, 0);
    }

    // The ranges `Nl4dParams::validate` enforces, as plain numbers so the test keeps covering the
    // true worst case if those ranges narrow.
    const SPATIAL_RADIUS_RANGE: std::ops::RangeInclusive<u32> = 1..=16;
    const TEMPORAL_RADIUS_RANGE: std::ops::RangeInclusive<u32> = 1..=8;

    #[test]
    fn every_spatial_and_temporal_radius_stays_under_the_safety_budget() {
        let budget = i32::MAX as f64 / CROSS_FRAME_SAFETY_FACTOR;

        for spatial_radius in SPATIAL_RADIUS_RANGE {
            for temporal_radius in TEMPORAL_RADIUS_RANGE {
                let refs_per_axis = ((PATCH_SIZE - 1) + 2 * spatial_radius) / STEP + 1;
                let contribs_per_pass = refs_per_axis as f64 * refs_per_axis as f64 * MAX_K as f64;
                let passes = (4 * temporal_radius + 1) as f64;
                let max_raw_value = contribs_per_pass * passes * ACCUM_CLAMP as f64;

                let scale = cross_frame_accum_scale(spatial_radius, temporal_radius) as f64;
                let worst_case_value = max_raw_value * scale;

                assert!(
                    worst_case_value <= budget,
                    "spatial_radius={spatial_radius} temporal_radius={temporal_radius}: \
                     scale={scale} gives worst-case value {worst_case_value}, over the \
                     budget {budget}",
                );
                assert!(
                    scale > 0.0 && scale.is_finite(),
                    "spatial_radius={spatial_radius} temporal_radius={temporal_radius}: \
                     scale={scale} is not a usable fixed-point scale",
                );
            }
        }
    }

    #[test]
    fn defaults_keep_at_least_a_2_15_scale() {
        let floor = 32_768.0f32;
        let derived = cross_frame_accum_scale(9, 2);

        assert!(
            derived >= floor,
            "derived scale {derived} at the defaults (spatial_radius=9, temporal_radius=2) \
             should be at least {floor}",
        );
    }

    #[test]
    fn kaiser_window_at_beta_zero_is_exactly_one_everywhere() {
        let window = kaiser_window(0.0);
        assert_eq!(window, [1.0f32; PATCH_SIZE as usize]);
    }

    /// An even tap count puts the centre between taps 3 and 4, so the rise is checked up to that
    /// pair.
    #[test]
    fn kaiser_window_is_symmetric_and_rises_to_the_centre() {
        for beta in [1.0f32, 2.0, 4.0, MAX_KAISER_BETA] {
            let window = kaiser_window(beta);
            for i in 0..4 {
                assert!(
                    (window[i] - window[7 - i]).abs() < 1e-6,
                    "beta {beta}: tap {i} is {} and its mirror {}",
                    window[i],
                    window[7 - i],
                );

                if i < 3 {
                    assert!(
                        window[i + 1] > window[i],
                        "beta {beta}: tap {} is not above tap {i}",
                        i + 1,
                    );
                }
            }

            assert!(
                window.iter().all(|&tap| tap > 0.0 && tap <= 1.0),
                "beta {beta}: a tap is not above zero and at most 1, {window:?}",
            );
        }
    }

    #[test]
    fn kaiser_window_end_taps_are_the_bessel_ratio() {
        for beta in [1.0f32, 2.0, 4.0] {
            let window = kaiser_window(beta);
            let expected = (1.0 / bessel_i0(beta as f64)) as f32;
            assert!(
                (window[0] - expected).abs() < 1e-6,
                "beta {beta}: end tap {} against the ratio {expected}",
                window[0],
            );
            assert!((window[7] - expected).abs() < 1e-6);
        }

        // Pins the end tap behind the `w[0]^2 = 0.193` at `beta = 2` quoted in `kaiser_window`'s doc.
        let beta_two_window = kaiser_window(2.0);
        assert!((beta_two_window[0] - 0.4388).abs() < 1e-3);
    }

    #[test]
    fn contribution_model_reproduces_the_documented_392_at_the_default_spatial_radius() {
        let spatial_radius = 9u32;
        let refs_per_axis = ((PATCH_SIZE - 1) + 2 * spatial_radius) / STEP + 1;
        assert_eq!(refs_per_axis, 7);
        assert_eq!(refs_per_axis * refs_per_axis * MAX_K, 392);
    }
}
