use crate::collab::PATCH_SIZE;
use crate::collab::constants::{ACCUM_SCALE, WEIGHT_GAIN, kaiser_window, spread_weight_map};
use crate::engine::MAX_GRID_1D;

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
