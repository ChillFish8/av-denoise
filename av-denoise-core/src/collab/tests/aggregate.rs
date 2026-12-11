use cubecl::prelude::*;
use cubecl::server::Handle;

use super::helpers::{make_client, noisy_flat_field};
use crate::collab::geometry::{cell_map_len, fused_cubes_x, ref_count, refs_along};
use crate::collab::kernels::aggregate::{
    ACCUM_SCALE,
    WEIGHT_GAIN,
    collab_normalise,
    collab_zero_accum,
    expand_weight_map,
    kaiser_window,
    spread_weight_map,
    weight_scale,
};
use crate::collab::kernels::fused::{CollabVariant, collab_fused};
use crate::collab::kernels::transforms::dct_noise_profile;
use crate::collab::{PATCH_SIZE, grid_frames, nan_cell_map};
use crate::engine::MAX_GRID_1D;
use crate::gpu::parity::read_cubecl;
use crate::nlmeans::{BLOCK_X, BLOCK_Y};
use crate::noise::tests::{CollabNoise, collab_noise_buffer};
use crate::noise::{DERIVED_WORDS, GRAIN_AUTOCOV_WORDS};
use crate::tune::gpu::zeroed_words;

/// The threads of one `collab_zero_accum` workgroup.
const ZERO_THREADS: u32 = 256;

/// One `collab_normalise` launch over a ring of accumulator regions.
pub(crate) struct NormaliseCase<'a> {
    /// Every region's accumulators, `channels` words per pixel.
    pub(crate) accum: &'a [i32],
    /// Every region's patch-weight map, one word per pixel.
    pub(crate) wsum: &'a [i32],
    /// The aggregation window's taps.
    pub(crate) kaiser: &'a [f32; PATCH_SIZE as usize],
    /// The frame width in pixels.
    pub(crate) width: u32,
    /// The frame height in pixels.
    pub(crate) height: u32,
    /// The channels of one pixel.
    pub(crate) channels: u32,
    /// The region the launch reads.
    pub(crate) region: u32,
}

impl NormaliseCase<'_> {
    pub(crate) fn pixels(&self) -> usize {
        (self.width * self.height) as usize
    }
}

/// What one normalise launch leaves behind.
pub(crate) struct NormaliseOutput {
    /// The finished frame, `channels` words per pixel.
    pub(crate) plane: Vec<f32>,
    /// Every region's accumulators after the launch.
    pub(crate) accum: Vec<i32>,
    /// Every region's weight map after the launch.
    pub(crate) wsum: Vec<i32>,
}

/// Runs one normalise launch on one backend.
pub(crate) type NormaliseRunner = fn(&NormaliseCase) -> NormaliseOutput;

/// One `collab_zero_accum` launch over a ring of accumulator regions.
pub(crate) struct ZeroCase<'a> {
    /// Every region's accumulators, `channels` words per pixel.
    pub(crate) accum: &'a [i32],
    /// Every region's patch-weight map, one word per pixel.
    pub(crate) wsum: &'a [i32],
    /// The pixels of one region.
    pub(crate) pixels: u32,
    /// The channels of one pixel.
    pub(crate) channels: u32,
    /// The region the launch clears.
    pub(crate) region: u32,
}

/// Both accumulators after one zero launch.
pub(crate) struct ZeroOutput {
    /// Every region's accumulators.
    pub(crate) accum: Vec<i32>,
    /// Every region's patch-weight map.
    pub(crate) wsum: Vec<i32>,
}

/// Runs one zero launch on one backend.
pub(crate) type ZeroRunner = fn(&ZeroCase) -> ZeroOutput;

fn read_i32s(client: &Client, handle: Handle, len: usize) -> Vec<i32> {
    let bytes = client.read_one(handle).expect("read an i32 buffer");
    i32::from_bytes(&bytes)[..len].to_vec()
}

/// Runs [collab_normalise] on CubeCL, as `normalise_region` launches it.
pub(crate) fn normalise_on_cubecl(case: &NormaliseCase) -> NormaliseOutput {
    let pixels = case.pixels();
    let frame_len = pixels * case.channels as usize;

    let client = make_client();
    let accum_bytes = i32::as_bytes(case.accum);
    let wsum_bytes = i32::as_bytes(case.wsum);
    let kaiser_bytes = f32::as_bytes(case.kaiser);
    let accum = client.create_from_slice(accum_bytes);
    let wsum = client.create_from_slice(wsum_bytes);
    let kaiser = client.create_from_slice(kaiser_bytes);
    let output = client.empty(frame_len * size_of::<f32>());

    let blocks_x = case.width.div_ceil(BLOCK_X);
    let blocks_y = case.height.div_ceil(BLOCK_Y);
    let grid = CubeCount::new_2d(blocks_x, blocks_y);
    let dim = CubeDim::new_2d(BLOCK_X, BLOCK_Y);
    let frame_offset = case.region * pixels as u32;
    let accum_len = case.accum.len();
    let wsum_len = case.wsum.len();
    let accum_launched = accum.clone();
    let wsum_launched = wsum.clone();
    let output_launched = output.clone();

    unsafe {
        let accum_arg = BufferArg::from_raw_parts(accum_launched, accum_len);
        let wsum_arg = BufferArg::from_raw_parts(wsum_launched, wsum_len);
        let kaiser_arg = BufferArg::from_raw_parts(kaiser, PATCH_SIZE as usize);
        let output_arg = BufferArg::from_raw_parts(output_launched, frame_len);

        collab_normalise::launch_unchecked(
            &client,
            grid,
            dim,
            case.channels as usize,
            accum_arg,
            wsum_arg,
            kaiser_arg,
            output_arg,
            frame_offset,
            case.width,
            case.height,
            case.channels,
        );
    }

    let mut plane = read_cubecl(&client, output);
    plane.truncate(frame_len);
    let accum = read_i32s(&client, accum, accum_len);
    let wsum = read_i32s(&client, wsum, wsum_len);

    NormaliseOutput { plane, accum, wsum }
}

/// Runs [collab_zero_accum] on CubeCL, as `scatter_pass` launches it.
///
/// The grid is clamped to [MAX_GRID_1D] workgroups and the kernel strides past it.
pub(crate) fn zero_on_cubecl(case: &ZeroCase) -> ZeroOutput {
    let frame_len = case.pixels * case.channels;
    let groups = frame_len.div_ceil(ZERO_THREADS).min(MAX_GRID_1D);
    let total_threads = groups * ZERO_THREADS;

    let client = make_client();
    let accum_bytes = i32::as_bytes(case.accum);
    let wsum_bytes = i32::as_bytes(case.wsum);
    let accum = client.create_from_slice(accum_bytes);
    let wsum = client.create_from_slice(wsum_bytes);
    let accum_len = case.accum.len();
    let wsum_len = case.wsum.len();
    let accum_launched = accum.clone();
    let wsum_launched = wsum.clone();

    unsafe {
        let accum_arg = BufferArg::from_raw_parts(accum_launched, accum_len);
        let wsum_arg = BufferArg::from_raw_parts(wsum_launched, wsum_len);

        collab_zero_accum::launch_unchecked(
            &client,
            CubeCount::new_1d(groups),
            CubeDim::new_1d(ZERO_THREADS),
            accum_arg,
            wsum_arg,
            case.region * case.pixels,
            case.pixels,
            case.channels,
            total_threads,
        );
    }

    let accum = read_i32s(&client, accum, accum_len);
    let wsum = read_i32s(&client, wsum, wsum_len);

    ZeroOutput { accum, wsum }
}

/// Normalises a one-region luma frame on `run`, giving the finished plane.
fn normalise_plane(
    run: NormaliseRunner,
    accum: &[i32],
    map: &[i32],
    width: u32,
    height: u32,
    kaiser: &[f32; PATCH_SIZE as usize],
) -> Vec<f32> {
    let pixels = (width * height) as usize;
    assert_eq!(accum.len(), pixels);
    assert_eq!(map.len(), pixels);

    let case = NormaliseCase {
        accum,
        wsum: map,
        kaiser,
        width,
        height,
        channels: 1,
        region: 0,
    };

    run(&case).plane
}

/// A weight map with `weight(tile)` at the origin of every `PATCH_SIZE` tile, so with an all-ones
/// window each pixel's weight sum is exactly its own tile's weight.
fn tiled_map(width: u32, height: u32, weight: impl Fn(usize) -> i32) -> Vec<i32> {
    let mut map = vec![0i32; (width * height) as usize];
    let tiles_x = width.div_ceil(PATCH_SIZE) as usize;
    for y in (0..height).step_by(PATCH_SIZE as usize) {
        for x in (0..width).step_by(PATCH_SIZE as usize) {
            let tile = (y / PATCH_SIZE) as usize * tiles_x + (x / PATCH_SIZE) as usize;
            map[(y * width + x) as usize] = weight(tile);
        }
    }
    map
}

fn tile_of(i: usize, width: u32) -> usize {
    let (x, y) = ((i as u32) % width, (i as u32) / width);
    (y / PATCH_SIZE) as usize * width.div_ceil(PATCH_SIZE) as usize + (x / PATCH_SIZE) as usize
}

#[test]
fn normalise_divides_one_accumulator_by_the_other() {
    check_normalise_divides_one_accumulator_by_the_other(normalise_on_cubecl);
}

pub(crate) fn check_normalise_divides_one_accumulator_by_the_other(run: NormaliseRunner) {
    let (width, height) = (21u32, 16u32);
    let pixels = (width * height) as usize;

    // Varied fills, so a transposed index or a dropped pixel changes the answer rather than vanishing
    // into a fixed point.
    let accum: Vec<i32> = (0..pixels).map(|i| (i as i32 % 97) * 1000 - 4000).collect();
    let tile_weight = |tile: usize| (tile as i32 % 13) + 1;
    let map = tiled_map(width, height, tile_weight);
    let kaiser = kaiser_window(0.0);

    let got = normalise_plane(run, &accum, &map, width, height, &kaiser);

    for i in 0..pixels {
        // The weight counts at `WEIGHT_GAIN` times `accum`'s scale, the one factor that does not cancel.
        let want = accum[i] as f32 * WEIGHT_GAIN / tile_weight(tile_of(i, width)) as f32;
        // Relative, because the ratios run into the thousands and a single-precision divide is only
        // good to about 1e-7 of the value.
        assert!(
            (got[i] - want).abs() <= want.abs() * 1e-6,
            "idx={i}: want {want} got {}",
            got[i]
        );
    }
}

#[test]
fn normalise_cancels_the_fixed_point_scale() {
    check_normalise_cancels_the_fixed_point_scale(normalise_on_cubecl);
}

pub(crate) fn check_normalise_cancels_the_fixed_point_scale(run: NormaliseRunner) {
    let (width, height) = (16u32, 16u32);
    let pixels = (width * height) as usize;

    let value = 0.375f32;
    let weight = 0.25f32;
    let covering = 7;

    let accum = vec![((value * weight * ACCUM_SCALE) as i32) * covering; pixels];
    let map = tiled_map(width, height, |_| {
        ((weight * ACCUM_SCALE * WEIGHT_GAIN) as i32) * covering
    });
    let kaiser = kaiser_window(0.0);

    let got = normalise_plane(run, &accum, &map, width, height, &kaiser);

    for (i, &pixel) in got.iter().enumerate() {
        assert!((pixel - value).abs() < 1e-4, "idx={i}: want {value} got {pixel}");
    }
}

/// Every origin reaches the pixels up to 7 right and down of it, each through the window tap at its
/// offset, which is what the old per-pixel weight scatter added.
#[test]
fn normalise_spreads_each_origin_through_the_window() {
    check_normalise_spreads_each_origin_through_the_window(normalise_on_cubecl);
}

pub(crate) fn check_normalise_spreads_each_origin_through_the_window(run: NormaliseRunner) {
    let (width, height) = (37u32, 29u32);
    let pixels = (width * height) as usize;
    let kaiser = kaiser_window(2.0);

    // Varied origin weights, compared with the unrounded host model.
    let map: Vec<i32> = (0..pixels)
        .map(|i| ((i * 7919) % 1000) as i32 * 1000 + 100_000)
        .collect();
    let accum = vec![1_000_000_000i32; pixels];

    let got = normalise_plane(run, &accum, &map, width, height, &kaiser);
    let spread = spread_weight_map(&map, width, height, &kaiser);

    for i in 0..pixels {
        let want = accum[i] as f64 * WEIGHT_GAIN as f64 / spread[i];
        assert!(
            (got[i] as f64 - want).abs() <= want.abs() * 1e-5,
            "idx={i}: want {want} got {}",
            got[i]
        );
    }
}

#[test]
fn a_zero_weight_sum_returns_the_accumulator_rather_than_a_nan() {
    check_a_zero_weight_sum_returns_the_accumulator_rather_than_a_nan(normalise_on_cubecl);
}

pub(crate) fn check_a_zero_weight_sum_returns_the_accumulator_rather_than_a_nan(run: NormaliseRunner) {
    let (width, height) = (16u32, 16u32);
    let pixels = (width * height) as usize;

    let accum = vec![1234i32; pixels];
    let map = vec![0i32; pixels];
    let kaiser = kaiser_window(0.0);

    let got = normalise_plane(run, &accum, &map, width, height, &kaiser);

    for (i, &pixel) in got.iter().enumerate() {
        assert!(pixel.is_finite(), "idx={i}: expected a finite value, got {pixel}");
        assert_eq!(pixel, 1234.0, "idx={i}");
    }
}

/// The weight map is read by the pixels around each origin, so normalise must leave it for the
/// caller's `collab_zero_accum` launch rather than clear it as it goes.
#[test]
fn normalise_zeroes_the_accumulator_region_and_leaves_the_weight_map() {
    check_normalise_zeroes_the_accumulator_region_and_leaves_the_weight_map(normalise_on_cubecl);
}

pub(crate) fn check_normalise_zeroes_the_accumulator_region_and_leaves_the_weight_map(run: NormaliseRunner) {
    let (width, height) = (21u32, 16u32);
    let pixels = (width * height) as usize;
    let channels = 2u32;
    let region_len = pixels * channels as usize;

    let accum_host: Vec<i32> = (0..2 * region_len as i32).map(|value| value + 1).collect();
    let wsum_host: Vec<i32> = (0..2 * pixels as i32).map(|value| value + 7).collect();
    let kaiser = kaiser_window(0.0);
    let case = NormaliseCase {
        accum: &accum_host,
        wsum: &wsum_host,
        kaiser: &kaiser,
        width,
        height,
        channels,
        region: 1,
    };

    let output = run(&case);

    assert_eq!(
        &output.accum[..region_len],
        &accum_host[..region_len],
        "the other region is untouched"
    );
    assert!(
        output.accum[region_len..].iter().all(|&value| value == 0),
        "every channel of the read region is zeroed"
    );
    assert_eq!(
        output.wsum, wsum_host,
        "normalise leaves the whole weight map as it was"
    );
}

#[test]
fn zero_accum_clears_both_buffers() {
    check_zero_accum_clears_both_buffers(zero_on_cubecl);
}

pub(crate) fn check_zero_accum_clears_both_buffers(run: ZeroRunner) {
    let (width, height) = (16u32, 16u32);
    let pixels = (width * height) as usize;

    let filled_accum = vec![42i32; pixels];
    let filled_wsum = vec![7i32; pixels];
    let case = ZeroCase {
        accum: &filled_accum,
        wsum: &filled_wsum,
        pixels: pixels as u32,
        channels: 1,
        region: 0,
    };

    let output = run(&case);

    let accum_cleared = output.accum.iter().all(|&value| value == 0);
    let wsum_cleared = output.wsum.iter().all(|&value| value == 0);
    assert!(accum_cleared);
    assert!(wsum_cleared);
}

/// The buffer needs 65,626 workgroups of 256 threads, past the 65,535 dispatch limit, and is not a
/// multiple of 256, so the tail both needs the grid clamp and lands mid-block.
///
/// A clamped one-thread-per-slot launch would stop short and leave the tail un-zeroed.
/// `collab_zero_accum` is grid-strided, so the clamped launch still walks every slot.
#[test]
fn zero_accum_clears_every_slot_of_a_buffer_past_the_grid_clamp() {
    check_zero_accum_clears_every_slot_of_a_buffer_past_the_grid_clamp(zero_on_cubecl);
}

pub(crate) fn check_zero_accum_clears_every_slot_of_a_buffer_past_the_grid_clamp(run: ZeroRunner) {
    let pixels = 16_800_005usize;
    assert!(
        pixels as u32 > MAX_GRID_1D * ZERO_THREADS,
        "test buffer must exceed the clamp point"
    );
    assert_ne!(
        pixels as u32 % ZERO_THREADS,
        0,
        "test buffer must not be a multiple of the block size"
    );

    let filled_accum = vec![42i32; pixels];
    let filled_wsum = vec![7i32; pixels];
    let case = ZeroCase {
        accum: &filled_accum,
        wsum: &filled_wsum,
        pixels: pixels as u32,
        channels: 1,
        region: 0,
    };

    let output = run(&case);

    for i in 0..pixels {
        assert_eq!(
            output.accum[i], 0,
            "accum[{i}] left un-zeroed past the clamp point"
        );
        assert_eq!(output.wsum[i], 0, "wsum[{i}] left un-zeroed past the clamp point");
    }
}

/// Groups, filters and aggregates a frame end to end, returning the finished plane and its weight sum.
///
/// The search runs at radius 1 on a one-frame ring whose neighbours fall below every `c_min`, so
/// only the single-frame scatter path runs.
fn run_scatter_stage(frame: &[f32], width: u32, height: u32, sigma: f32) -> (Vec<f32>, Vec<i32>) {
    run_scatter_stage_windowed(frame, width, height, sigma, 0.0)
}

/// [run_scatter_stage] with the aggregation window's beta chosen by the caller.
///
/// A beta of `0.0` is a uniform blend.
fn run_scatter_stage_windowed(
    frame: &[f32],
    width: u32,
    height: u32,
    sigma: f32,
    kaiser_beta: f32,
) -> (Vec<f32>, Vec<i32>) {
    let client = make_client();
    let refs_y = refs_along(height);
    let refs = ref_count(width, height);
    let pixels = (width * height) as usize;

    let frame_bytes = f32::as_bytes(frame);
    let mv_dummy_bytes = i32::as_bytes(&[0i32; 4]);
    let conf_dummy_bytes = f32::as_bytes(&[f32::NEG_INFINITY; 2]);
    let slots_dummy_bytes = u32::as_bytes(&[0u32; 2]);
    let input = client.create_from_slice(frame_bytes);
    let mv_dummy = client.create_from_slice(mv_dummy_bytes);
    let conf_dummy = client.create_from_slice(conf_dummy_bytes);
    let slots_dummy = client.create_from_slice(slots_dummy_bytes);
    let accum = client.empty(pixels * size_of::<i32>());
    let wsum = client.empty(pixels * size_of::<i32>());
    let group_weight = client.empty(refs * size_of::<f32>());

    let profile = dct_noise_profile(0.0);
    let sigma_values = [sigma];
    let scale = weight_scale(sigma, &profile);
    let noise_values = CollabNoise {
        sigma: &sigma_values,
        weight_scale: scale,
    };
    let noise_buf = collab_noise_buffer(&client, noise_values);
    let profile_bytes = f32::as_bytes(&profile);
    let profile_buf = client.create_from_slice(profile_bytes);
    let kaiser = kaiser_window(kaiser_beta);
    let kaiser_bytes = f32::as_bytes(&kaiser);
    let kaiser_buf = client.create_from_slice(kaiser_bytes);
    let unused_words = [0.0f32];
    let unused_bytes = f32::as_bytes(&unused_words);
    let unused_colour = client.create_from_slice(unused_bytes);
    let unused_table = zeroed_words(&client, GRAIN_AUTOCOV_WORDS as usize);
    let noise_map = nan_cell_map(&client, width, height);
    let noise_map_len = cell_map_len(width, height);

    let output = client.empty(pixels * size_of::<f32>());

    let zero_dim = 256u32;
    let zero_grid = (pixels as u32).div_ceil(zero_dim);
    let variant = CollabVariant::for_client(&client);
    let cubes_x = fused_cubes_x(width, variant.groups);
    let fused_grid = CubeCount::new_2d(cubes_x, refs_y);
    let fused_dim = CubeDim::new_1d(variant.lanes());
    let grid_frame_count = grid_frames(1);
    let refs_x = refs_along(width);
    let blocks_x = width.div_ceil(BLOCK_X);
    let blocks_y = height.div_ceil(BLOCK_Y);
    let normalise_grid = CubeCount::new_2d(blocks_x, blocks_y);
    let normalise_dim = CubeDim::new_2d(BLOCK_X, BLOCK_Y);

    let channels = 1usize;

    unsafe {
        collab_zero_accum::launch_unchecked(
            &client,
            CubeCount::new_1d(zero_grid),
            CubeDim::new_1d(zero_dim),
            BufferArg::from_raw_parts(accum.clone(), pixels),
            BufferArg::from_raw_parts(wsum.clone(), pixels),
            0u32,
            pixels as u32,
            1u32,
            zero_grid * zero_dim,
        );

        let ring_scalar = BufferArg::from_raw_parts(input.clone(), pixels);
        collab_fused::launch_unchecked::<f32>(
            &client,
            fused_grid,
            fused_dim,
            channels,
            BufferArg::from_raw_parts(input.clone(), pixels),
            ring_scalar,
            BufferArg::from_raw_parts(input.clone(), channels),
            BufferArg::from_raw_parts(mv_dummy, 4),
            BufferArg::from_raw_parts(conf_dummy, 2),
            BufferArg::from_raw_parts(slots_dummy, 2),
            BufferArg::from_raw_parts(noise_buf, DERIVED_WORDS as usize),
            BufferArg::from_raw_parts(unused_colour.clone(), 1),
            BufferArg::from_raw_parts(unused_colour, 1),
            BufferArg::from_raw_parts(noise_map, noise_map_len),
            BufferArg::from_raw_parts(profile_buf, 8),
            BufferArg::from_raw_parts(kaiser_buf.clone(), PATCH_SIZE as usize),
            BufferArg::from_raw_parts(unused_table, GRAIN_AUTOCOV_WORDS as usize),
            BufferArg::from_raw_parts(accum.clone(), pixels),
            BufferArg::from_raw_parts(wsum.clone(), pixels),
            BufferArg::from_raw_parts(group_weight, refs),
            0u32,
            0.0f32,
            2.7f32,
            ACCUM_SCALE,
            0.0f32,
            0u32,
            false,
            1u32,
            grid_frame_count,
            2u32,
            1u32,
            8u32,
            8u32,
            1u32,
            1u32,
            width,
            height,
            1u32,
            9u32,
            refs_x,
            0.0f32,
            false,
            false,
            variant,
        );
    }

    // The scatter leaves a patch-weight map, which is spread into per-pixel sums on the host.
    let wsum_handle = wsum.clone();
    let wsum_bytes = client.read_one(wsum_handle).expect("wsum readback failed");
    let weight_sum = expand_weight_map(&i32::from_bytes(&wsum_bytes)[..pixels], width, height, &kaiser);
    let output_launched = output.clone();

    unsafe {
        let accum_arg = BufferArg::from_raw_parts(accum, pixels);
        let wsum_arg = BufferArg::from_raw_parts(wsum, pixels);
        let kaiser_arg = BufferArg::from_raw_parts(kaiser_buf, PATCH_SIZE as usize);
        let output_arg = BufferArg::from_raw_parts(output_launched, pixels);

        collab_normalise::launch_unchecked(
            &client,
            normalise_grid,
            normalise_dim,
            1usize,
            accum_arg,
            wsum_arg,
            kaiser_arg,
            output_arg,
            0u32,
            width,
            height,
            1u32,
        );
    }

    let output_bytes = client.read_one(output).expect("output readback failed");
    let plane = f32::from_bytes(&output_bytes)[..pixels].to_vec();

    (plane, weight_sum)
}

/// At `sigma = 0` the hard threshold keeps every coefficient, so each member's filtered patch is an
/// exact copy of the input at that member's own position.
///
/// Every contribution a pixel receives is then its own input value, and the weighted mean of
/// identical values is that value, so the scatter and normalise path must reproduce the input. A
/// member written to the reference's position, a transposed `x`/`y` or an off-by-one pixel index
/// all pull in a neighbouring pixel's value and move the result.
#[test]
fn scattering_every_member_at_zero_sigma_reproduces_the_input() {
    let (width, height) = (48u32, 40u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.05);

    let (output, _) = run_scatter_stage(&frame, width, height, 0.0);

    for (idx, (&want, &have)) in frame.iter().zip(output.iter()).enumerate() {
        assert!(
            (want - have).abs() < 2e-3,
            "idx={idx}: want {want} got {have}, the scatter moved a pixel"
        );
    }
}

/// Reference patches sit on a stride-`STEP` grid and are `PATCH_SIZE` wide, so they cover any pixel
/// at most nine times. Members come from a radius-9 window around their reference, so writing every
/// member back gives an interior pixel far more contributions than that.
///
/// The weight sum is read because aggregation divides by it. A flat noise field gives every group the
/// same retained variance and so the same weight, which makes the sum proportional to the number of
/// covering patches.
#[test]
fn every_member_reaches_the_weight_sum_not_only_the_reference_patch() {
    let (width, height) = (64u32, 64u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.02);

    let (_, wsum) = run_scatter_stage(&frame, width, height, 0.02);

    // Away from the edges, where the search window is not truncated.
    let mut interior: Vec<i32> = Vec::new();
    for y in 16..height - 16 {
        for x in 16..width - 16 {
            interior.push(wsum[(y * width + x) as usize]);
        }
    }

    assert!(!interior.is_empty());

    let smallest = *interior.iter().min().expect("interior is non-empty");
    assert!(
        smallest > 0,
        "every interior pixel must receive at least one contribution"
    );

    // The smallest interior sum is at least one group's weight, so the spread is a lower bound on the
    // largest contribution count. Nine is the reference-only ceiling.
    let per_patch = interior
        .iter()
        .map(|&weight| weight as f64)
        .fold(f64::INFINITY, f64::min);
    let biggest = *interior.iter().max().expect("interior is non-empty") as f64;
    let spread = biggest / per_patch;
    assert!(
        spread > 9.0,
        "expected some interior pixel to collect more than the nine covering reference \
         patches a member-0-only writeback could manage, got a spread of {spread}",
    );
}

/// A window applied to the value but not the weight would pull pixels toward zero, hardest at the
/// patch edges. Flat content shows that exactly, since the weighted mean of one value is that value.
#[test]
fn the_aggregation_window_leaves_flat_content_flat() {
    let (width, height) = (64u32, 64u32);
    let level = 0.5f32;
    let frame = vec![level; (width * height) as usize];

    let (plane, wsum) = run_scatter_stage_windowed(&frame, width, height, 0.02, 2.0);

    for (idx, (&got, &weight)) in plane.iter().zip(wsum.iter()).enumerate() {
        assert!(weight > 0, "pixel {idx} collected no weight at all");
        assert!(
            (got - level).abs() < 1e-3,
            "pixel {idx} came back at {got}, not the {level} every patch carried",
        );
    }
}

/// The window enters only at the scatter, so the two runs differ by the taper alone.
#[test]
fn the_aggregation_window_reweights_the_blend() {
    let (width, height) = (64u32, 64u32);
    let frame = noisy_flat_field(width, height, 0.5, 0.05);

    let (uniform, _) = run_scatter_stage_windowed(&frame, width, height, 0.02, 0.0);
    let (windowed, _) = run_scatter_stage_windowed(&frame, width, height, 0.02, 2.0);

    let moved = uniform
        .iter()
        .zip(windowed.iter())
        .filter(|(uniform_value, windowed_value)| (*uniform_value - *windowed_value).abs() > 1e-4)
        .count();
    assert!(
        moved > uniform.len() / 100,
        "expected the taper to move a real share of the plane, only {moved} of {} pixels \
         moved at all",
        uniform.len(),
    );
}
