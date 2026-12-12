use crate::noise::temporal::{
    BLOCK_MOVED_LANE,
    TEMPORAL_NOISE_BLOCK,
    temporal_stats_blocks,
    temporal_stats_record_len,
    texture_lane,
};
use crate::noise::{IMMERKAER_BLOCK_X, IMMERKAER_BLOCK_Y, IMMERKAER_LANES, NOISE_BLOCK_1D};

/// The side of one texture cell in pixels, and the cells on each side of a temporal block.
const CELL_SIDE: u32 = 4;

/// The texture cells in one temporal block.
const BLOCK_CELLS: u32 = CELL_SIDE * CELL_SIDE;

/// The channels a ring holds at most.
const MAX_CHANNELS: usize = 2;

/// One interleaved ring of `channels` samples per pixel.
#[derive(Copy, Clone)]
struct Ring<'a> {
    /// The samples of every frame, pixel by pixel.
    samples: &'a [f32],
    /// The frame width in pixels.
    width: u32,
    /// The frame height in pixels.
    height: u32,
    /// The interleaved channels per pixel.
    channels: u32,
}

impl Ring<'_> {
    fn sample(self, slot: u32, x: u32, y: u32, channel: u32) -> f32 {
        let pixel = (slot * self.height + y) * self.width + x;
        let word = pixel * self.channels + channel;
        self.samples[word as usize]
    }

    /// The Immerkær mask response of `channel` at pixel `(x, y)` of frame 0.
    ///
    /// The corners add to four times the centre, then twice the edges come off, each step with one
    /// rounding as the kernel's two `Fma`s do. Border pixels and pixels past the frame read 0.
    fn mask_response(self, x: u32, y: u32, channel: u32) -> f32 {
        let inside_x = (x >= 1) & (x + 1 < self.width);
        let inside_y = (y >= 1) & (y + 1 < self.height);
        if !(inside_x & inside_y) {
            return 0.0;
        }

        let middle = self.sample(0, x, y, channel);
        let left = self.sample(0, x - 1, y, channel);
        let right = self.sample(0, x + 1, y, channel);
        let above = self.sample(0, x, y - 1, channel);
        let below = self.sample(0, x, y + 1, channel);
        let up_left = self.sample(0, x - 1, y - 1, channel);
        let up_right = self.sample(0, x + 1, y - 1, channel);
        let down_left = self.sample(0, x - 1, y + 1, channel);
        let down_right = self.sample(0, x + 1, y + 1, channel);

        let edges = left + right + above + below;
        let corners = up_left + up_right + down_left + down_right;
        let middle_and_corners = middle.mul_add(4.0, corners);
        edges.mul_add(-2.0, middle_and_corners)
    }
}

/// The per-block Immerkær partials of frame 0 of `ring`, summed the way the partial kernel sums them.
///
/// Each block of [IMMERKAER_BLOCK_X](crate::noise::IMMERKAER_BLOCK_X) by
/// [IMMERKAER_BLOCK_Y](crate::noise::IMMERKAER_BLOCK_Y) pixels sums the absolute mask response of
/// each lane over its pixels in row-major order. Lanes past `channels` hold 0.
pub(crate) fn host_noise_partials(ring: &[f32], width: u32, height: u32, channels: u32) -> Vec<f32> {
    let frame = Ring {
        samples: ring,
        width,
        height,
        channels,
    };
    let blocks_x = width.div_ceil(IMMERKAER_BLOCK_X);
    let blocks_y = height.div_ceil(IMMERKAER_BLOCK_Y);
    let mut partials = Vec::with_capacity((blocks_x * blocks_y * IMMERKAER_LANES) as usize);

    for block_y in 0..blocks_y {
        for block_x in 0..blocks_x {
            for lane in 0..IMMERKAER_LANES {
                let total = block_response_total(frame, block_x, block_y, lane);
                partials.push(total);
            }
        }
    }

    partials
}

/// The sum of the absolute mask responses of `lane` over one partials block, in thread order.
fn block_response_total(frame: Ring, block_x: u32, block_y: u32, lane: u32) -> f32 {
    let mut total = 0.0_f32;

    for local_y in 0..IMMERKAER_BLOCK_Y {
        for local_x in 0..IMMERKAER_BLOCK_X {
            let x = block_x * IMMERKAER_BLOCK_X + local_x;
            let y = block_y * IMMERKAER_BLOCK_Y + local_y;
            let magnitude = if lane < frame.channels {
                let response = frame.mask_response(x, y, lane);
                response.abs()
            } else {
                0.0
            };
            total += magnitude;
        }
    }

    total
}

/// The per-lane totals of the first `block_count` blocks of `partials`, summed the way the reduce
/// kernel sums them.
///
/// Thread `t` of [NOISE_BLOCK_1D](crate::noise::NOISE_BLOCK_1D) sums every partial at `t` plus a
/// multiple of the thread count. The thread sums then add up in thread order.
pub(crate) fn host_noise_reduce(partials: &[f32], block_count: u32) -> Vec<f32> {
    let mut totals = Vec::with_capacity(IMMERKAER_LANES as usize);

    for lane in 0..IMMERKAER_LANES {
        let mut total = 0.0_f32;

        for thread in 0..NOISE_BLOCK_1D {
            let thread_sum = strided_partial_sum(partials, block_count, thread, lane);
            total += thread_sum;
        }

        totals.push(total);
    }

    totals
}

/// The sum of `lane` over the partials from `first` up to `block_count`, a thread count apart.
fn strided_partial_sum(partials: &[f32], block_count: u32, first: u32, lane: u32) -> f32 {
    let mut sum = 0.0_f32;
    let mut partial = first;

    while partial < block_count {
        let word = partial * IMMERKAER_LANES + lane;
        sum += partials[word as usize];
        partial += NOISE_BLOCK_1D;
    }

    sum
}

/// The ring slots a temporal record differences.
#[derive(Copy, Clone)]
struct TemporalSlots {
    /// The slot measured.
    current: u32,
    /// The slot it is differenced against.
    previous: u32,
}

/// One temporal block's per-pixel residuals and new-frame samples, in thread order.
struct BlockPixels {
    /// The new slot minus the previous slot, 0 outside the frame.
    residuals: Vec<[f32; MAX_CHANNELS]>,
    /// The new slot's samples, 0 outside the frame.
    new_values: Vec<[f32; MAX_CHANNELS]>,
    /// Whether each pixel lies inside the frame.
    valid: Vec<bool>,
    /// The block's in-frame width in pixels.
    block_w: u32,
    /// The block's in-frame height in pixels.
    block_h: u32,
}

/// The temporal residual records of slot `current` against slot `previous` of `ring`, with every
/// block held still.
///
/// Each record sums its lanes in thread order and computes each channel's texture from the 4x4
/// cell means of the new slot. The moved lane reads 0.
pub(crate) fn host_temporal_noise_stats(
    ring: &[f32],
    width: u32,
    height: u32,
    channels: u32,
    current: u32,
    previous: u32,
) -> Vec<f32> {
    let frames = Ring {
        samples: ring,
        width,
        height,
        channels,
    };
    let slots = TemporalSlots { current, previous };
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    let record_len = temporal_stats_record_len(channels) as usize;
    let mut stats = Vec::with_capacity((blocks_x * blocks_y) as usize * record_len);

    for block_y in 0..blocks_y {
        for block_x in 0..blocks_x {
            let pixels = block_pixels(frames, slots, block_x, block_y);
            let record = block_record(&pixels, channels);
            stats.extend_from_slice(&record);
        }
    }

    stats
}

fn block_pixels(frames: Ring, slots: TemporalSlots, block_x: u32, block_y: u32) -> BlockPixels {
    let origin_x = block_x * TEMPORAL_NOISE_BLOCK;
    let origin_y = block_y * TEMPORAL_NOISE_BLOCK;
    let threads = (TEMPORAL_NOISE_BLOCK * TEMPORAL_NOISE_BLOCK) as usize;
    let mut pixels = BlockPixels {
        residuals: Vec::with_capacity(threads),
        new_values: Vec::with_capacity(threads),
        valid: Vec::with_capacity(threads),
        block_w: TEMPORAL_NOISE_BLOCK.min(frames.width - origin_x),
        block_h: TEMPORAL_NOISE_BLOCK.min(frames.height - origin_y),
    };

    for local_y in 0..TEMPORAL_NOISE_BLOCK {
        for local_x in 0..TEMPORAL_NOISE_BLOCK {
            let x = origin_x + local_x;
            let y = origin_y + local_y;
            let valid = (x < frames.width) & (y < frames.height);
            let mut residual = [0.0_f32; MAX_CHANNELS];
            let mut new_value = [0.0_f32; MAX_CHANNELS];

            if valid {
                for channel in 0..frames.channels {
                    let new_sample = frames.sample(slots.current, x, y, channel);
                    let previous_sample = frames.sample(slots.previous, x, y, channel);
                    residual[channel as usize] = new_sample - previous_sample;
                    new_value[channel as usize] = new_sample;
                }
            }

            pixels.residuals.push(residual);
            pixels.new_values.push(new_value);
            pixels.valid.push(valid);
        }
    }

    pixels
}

fn block_record(pixels: &BlockPixels, channels: u32) -> Vec<f32> {
    let record_len = temporal_stats_record_len(channels) as usize;
    let summed_lanes = texture_lane(channels, 0);
    let mut record = vec![0.0_f32; record_len];

    for lane in 0..summed_lanes {
        let mut total = 0.0_f32;

        for thread in 0..pixels.valid.len() {
            let value = lane_value(pixels, channels, thread, lane);
            total += value;
        }

        record[lane as usize] = total;
    }

    for channel in 0..channels {
        let tile: Vec<f32> = pixels
            .new_values
            .iter()
            .map(|values| values[channel as usize])
            .collect();
        let texture = cell_texture(&tile, pixels.block_w, pixels.block_h);
        let lane = texture_lane(channels, channel);
        record[lane as usize] = texture;
    }

    let moved_lane = 2 * channels + BLOCK_MOVED_LANE;
    record[moved_lane as usize] = 0.0;

    record
}

/// The value thread `thread` adds to record lane `lane`.
///
/// The first `channels` lanes hold the residuals, the next `channels` their squares and the last
/// the product of the channel-0 residual with the next pixel's in the same block row.
fn lane_value(pixels: &BlockPixels, channels: u32, thread: usize, lane: u32) -> f32 {
    if lane < channels {
        return pixels.residuals[thread][lane as usize];
    }

    if lane < 2 * channels {
        let residual = pixels.residuals[thread][(lane - channels) as usize];
        return residual * residual;
    }

    let local_x = thread as u32 % TEMPORAL_NOISE_BLOCK;
    let pair_valid = pixels.valid[thread] & (local_x + 1 < pixels.block_w);
    if !pair_valid {
        return 0.0;
    }

    let here = pixels.residuals[thread][0];
    let next = pixels.residuals[thread + 1][0];
    here * next
}

/// The mean squared difference between adjacent 4x4 cell means that lie fully inside the block.
///
/// Each step adds its square with one rounding, as the kernel's `Fma` does. The host divides by the
/// pair count exactly, while the kernel multiplies by the driver's reciprocal, so the two can differ
/// by an ULP. A block with fewer than two such cells reads 0.
fn cell_texture(tile: &[f32], block_w: u32, block_h: u32) -> f32 {
    let mut cells = [0.0_f32; BLOCK_CELLS as usize];

    for (cell_index, cell_mean) in cells.iter_mut().enumerate() {
        let cell_x = cell_index as u32 % CELL_SIDE;
        let cell_y = cell_index as u32 / CELL_SIDE;
        let mut cell = 0.0_f32;

        for dy in 0..CELL_SIDE {
            for dx in 0..CELL_SIDE {
                let row = CELL_SIDE * cell_y + dy;
                let column = CELL_SIDE * cell_x + dx;
                let index = row * TEMPORAL_NOISE_BLOCK + column;
                cell += tile[index as usize];
            }
        }

        *cell_mean = cell / 16.0;
    }

    let full_cols = block_w / CELL_SIDE;
    let full_rows = block_h / CELL_SIDE;
    let mut energy = 0.0_f32;
    let mut pairs = 0_u32;

    for cell_y in 0..full_rows {
        for cell_x in 0..full_cols {
            let here = cells[(cell_y * CELL_SIDE + cell_x) as usize];

            if cell_x + 1 < full_cols {
                let right_cell = cells[(cell_y * CELL_SIDE + cell_x + 1) as usize];
                let step_x = here - right_cell;
                energy = step_x.mul_add(step_x, energy);
                pairs += 1;
            }

            if cell_y + 1 < full_rows {
                let below_cell = cells[((cell_y + 1) * CELL_SIDE + cell_x) as usize];
                let step_y = here - below_cell;
                energy = step_y.mul_add(step_y, energy);
                pairs += 1;
            }
        }
    }

    if pairs == 0 {
        return 0.0;
    }

    energy / pairs as f32
}
