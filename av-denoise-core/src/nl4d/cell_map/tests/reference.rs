use super::{CODE_RANGE, Fixture, FixtureColour, Readings};
use crate::nl4d::cell_map::fields::{
    CELL_A,
    CELL_APOOL,
    CELL_CALM,
    CELL_CAP,
    CELL_CB,
    CELL_CC,
    CELL_CR,
    CELL_E,
    CELL_EFIRST,
    CELL_FIELDS,
    CELL_LUMA,
    CELL_N,
    CELL_OK,
    CELL_P,
    CELL_TEX,
    CELL_V,
    CELL_W,
    KEYS_PER_CELL,
    LAG_BITS,
    LAG_COUNT,
    LAG_NEXT,
    LAG_PREVIOUS,
    NO_NEIGHBOUR,
    READING_CAP,
    SPATIAL_TAG,
    STATE_FIELDS,
};
use crate::noise::NOISE_CURVE_BINS;
use crate::noise::colour::{
    COLOUR_BRIGHTNESS_BINS,
    COLOUR_BRIGHTNESS_STEP,
    COLOUR_MEAN_FIELDS,
    COLOUR_SATURATION_CENTRES,
};
use crate::noise::select::{UNTAGGED, order_key_host};

const CELL: usize = 8;
const PIXELS: usize = CELL * CELL;
const LAGS: usize = LAG_COUNT as usize;

/// One 8x8 block of samples in codes, row-major.
type Block = [f64; PIXELS];

/// One lag's reading of a cell.
struct LagReading {
    variance: f64,
    ok: bool,
    aligned_fit: f64,
    pair_fit: f64,
    flatness: f64,
    moved: bool,
}

/// The block's mean, and its residual sum of squares after the best-fit plane is removed, over 61.
fn plane_fit_variance(block: &Block) -> f64 {
    let mean = block.iter().sum::<f64>() / PIXELS as f64;
    let ramp: Vec<f64> = (0..CELL).map(|index| index as f64 - 3.5).collect();
    let norm = ramp.iter().map(|value| value * value).sum::<f64>() * CELL as f64;

    let mut slope_x = 0.0;
    let mut slope_y = 0.0;
    for y in 0..CELL {
        for x in 0..CELL {
            let centred = block[y * CELL + x] - mean;
            slope_x += centred * ramp[x];
            slope_y += centred * ramp[y];
        }
    }

    slope_x /= norm;
    slope_y /= norm;

    let mut residual = 0.0;
    for y in 0..CELL {
        for x in 0..CELL {
            let fitted = mean + slope_x * ramp[x] + slope_y * ramp[y];
            let gap = block[y * CELL + x] - fitted;
            residual += gap * gap;
        }
    }

    residual / (PIXELS - 3) as f64
}

/// The squared neighbour differences of the block's 4x4 grid of 2x2 means, over 24.
fn flatness(block: &Block) -> f64 {
    let mut grid = [[0.0f64; 4]; 4];
    for y in 0..CELL {
        for x in 0..CELL {
            grid[y / 2][x / 2] += block[y * CELL + x] / 4.0;
        }
    }

    let mut total = 0.0;
    for row in &grid {
        for pair in row.windows(2) {
            let across = pair[1] - pair[0];
            total += across * across;
        }
    }

    for rows in grid.windows(2) {
        for (upper, lower) in rows[0].iter().zip(&rows[1]) {
            let down = lower - upper;
            total += down * down;
        }
    }

    total / 24.0
}

/// The mean and the halved, bias-corrected variance of a residual.
fn pair_moments(residual: &Block) -> (f64, f64) {
    let mean = residual.iter().sum::<f64>() / PIXELS as f64;
    let square = residual.iter().map(|value| value * value).sum::<f64>() / PIXELS as f64;
    let spread = (square - mean * mean).max(0.0);
    let variance = spread * PIXELS as f64 / (PIXELS - 1) as f64 / 2.0;

    (mean, variance)
}

fn mean_gate(mean: f64, variance: f64) -> bool {
    let spread = (2.0 * variance / 16.0).sqrt();
    let limit = f64::max(0.5, 2.5 * spread);

    mean.abs() < limit
}

fn clamp_axis(value: i64, limit: u32) -> usize {
    let top = i64::from(limit) - 1;

    value.clamp(0, top) as usize
}

/// The cell's 8x8 block of frame `slot`, every pixel moved by `vector` and clamped to the frame.
fn read_block(fixture: &Fixture, slot: u32, cell_x: u32, cell_y: u32, vector: [i32; 2]) -> Block {
    let frame = &fixture.frames[slot as usize];
    let width = fixture.width as usize;
    let origin_x = i64::from(cell_x) * 8;
    let origin_y = i64::from(cell_y) * 8;
    let shift_x = i64::from(vector[0]);
    let shift_y = i64::from(vector[1]);
    let codes = f64::from(CODE_RANGE);
    let mut block = [0.0f64; PIXELS];

    for py in 0..CELL {
        for px in 0..CELL {
            let x = clamp_axis(origin_x + px as i64, fixture.width);
            let y = clamp_axis(origin_y + py as i64, fixture.height);
            let moved_x = clamp_axis(x as i64 + shift_x, fixture.width);
            let moved_y = clamp_axis(y as i64 + shift_y, fixture.height);
            let sample = frame[moved_y * width + moved_x];
            block[py * CELL + px] = f64::from(sample) * codes;
        }
    }

    block
}

fn block_vector(fixture: &Fixture, neighbour: usize, cell_x: u32, cell_y: u32) -> [i32; 2] {
    let block_x = (cell_x * 8 / fixture.blk_step).min(fixture.blocks_x() - 1);
    let block_y = (cell_y * 8 / fixture.blk_step).min(fixture.blocks_y() - 1);
    let block = block_y * fixture.blocks_x() + block_x;

    fixture.vectors[neighbour][block as usize]
}

fn lag_reading(fixture: &Fixture, centre: &Block, neighbour: usize, cell_x: u32, cell_y: u32) -> LagReading {
    let slot = fixture.neighbour_slots[neighbour];
    let vector = block_vector(fixture, neighbour, cell_x, cell_y);
    let still = read_block(fixture, slot, cell_x, cell_y, [0, 0]);
    let moved = read_block(fixture, slot, cell_x, cell_y, vector);

    let still_residual: Block = std::array::from_fn(|index| centre[index] - still[index]);
    let moved_residual: Block = std::array::from_fn(|index| centre[index] - moved[index]);
    let (still_mean, still_variance) = pair_moments(&still_residual);
    let (moved_mean, moved_variance) = pair_moments(&moved_residual);
    let still_raw = 2.0 * still_variance + still_mean * still_mean;
    let moved_raw = 2.0 * moved_variance + moved_mean * moved_mean;
    let follow = moved_raw < 0.5 * still_raw;

    let (other, mean, variance) = if follow {
        (moved, moved_mean, moved_variance)
    } else {
        (still, still_mean, still_variance)
    };
    let pair: Block = std::array::from_fn(|index| (centre[index] + other[index]) / 2.0);

    LagReading {
        variance,
        ok: mean_gate(mean, variance),
        aligned_fit: plane_fit_variance(&other),
        pair_fit: plane_fit_variance(&pair),
        flatness: flatness(&pair),
        moved: follow && vector != [0, 0],
    }
}

/// The neighbour index the packed lag table gives lag `lag`, if it has a frame.
fn lag_neighbour(packed: u32, lag: usize) -> Option<usize> {
    let shift = lag as u32 * LAG_BITS;
    let neighbour = (packed >> shift) & NO_NEIGHBOUR;

    (neighbour != NO_NEIGHBOUR).then_some(neighbour as usize)
}

fn raw_sigma(fixture: &Fixture) -> f64 {
    if fixture.sigma_scale <= 0.0 {
        return 0.0;
    }

    f64::from(fixture.sigma) / f64::from(fixture.sigma_scale)
}

fn curve_ratio(curve: &[f32; NOISE_CURVE_BINS], luma: f64) -> f64 {
    let bins = NOISE_CURVE_BINS as f64;
    let position = (luma * bins - 0.5).clamp(0.0, bins - 1.0);
    let lower = (position.floor() as usize).min(NOISE_CURVE_BINS - 2);
    let fraction = position - lower as f64;
    let lower_ratio = f64::from(curve[lower]);
    let upper_ratio = f64::from(curve[lower + 1]);

    lower_ratio + (upper_ratio - lower_ratio) * fraction
}

/// The block mean Cb and Cr of the colour block that holds the cell's centre.
fn cell_chroma(fixture: &Fixture, cell_x: u32, cell_y: u32) -> (f64, f64) {
    let Some(colour) = fixture.colour.as_ref() else {
        return (0.0, 0.0);
    };

    let blocks_x = fixture.width.div_ceil(16);
    let block = ((cell_y * 8 + 4) / 16) * blocks_x + (cell_x * 8 + 4) / 16;
    let base = (block * COLOUR_MEAN_FIELDS) as usize;

    let cb = colour.means[base + 1];
    let cr = colour.means[base + 2];

    (f64::from(cb), f64::from(cr))
}

/// The fractional saturation index of chroma magnitude `saturation`, clamped to the centres.
fn saturation_position(saturation: f64) -> f64 {
    let centres = COLOUR_SATURATION_CENTRES.map(f64::from);
    let last = centres.len() - 1;
    let upper = (1..last)
        .find(|&index| saturation < centres[index])
        .unwrap_or(last);
    let segment = upper - 1;
    let low = centres[segment];
    let high = centres[segment + 1];
    let position = segment as f64 + (saturation - low) / (high - low);

    position.clamp(0.0, last as f64)
}

/// The luma colour gain of `colour`'s table at a cell of luma `luma`, Cb `cb` and Cr `cr` in codes.
fn colour_gain(colour: &FixtureColour, luma: f64, cb: f64, cr: f64) -> f64 {
    let last_brightness = f64::from(COLOUR_BRIGHTNESS_BINS - 1);
    let raw_brightness = luma / f64::from(COLOUR_BRIGHTNESS_STEP) - 0.5;
    let brightness = raw_brightness.clamp(0.0, last_brightness);
    let saturation = cb.hypot(cr);
    let level = saturation_position(saturation);
    let brightness_part = f64::from(colour.brightness_slope) * brightness;
    let saturation_part = f64::from(colour.saturation_slope) * level;
    let log_gain = f64::from(colour.offset) + brightness_part + saturation_part;

    log_gain.exp()
}

fn table_level(fixture: &Fixture, luma_codes: f64, cb: f64, cr: f64) -> f64 {
    let normalised = luma_codes / f64::from(CODE_RANGE);
    let ratio = fixture
        .curve
        .as_ref()
        .map_or(1.0, |curve| curve_ratio(curve, normalised));
    let gain = fixture.colour.as_ref().map_or(1.0, |colour| {
        let scaled_luma = normalised * f64::from(colour.scale);
        colour_gain(colour, scaled_luma, cb, cr)
    });
    let scale = (ratio * gain).clamp(0.33, 6.0);

    raw_sigma(fixture) * f64::from(CODE_RANGE) * scale
}

/// The host's readings of `fixture`, starting from history `prior`, zeroed first when
/// `stream_start` is set.
pub(super) fn host_readings(fixture: &Fixture, prior: &[f32], stream_start: bool) -> Readings {
    let cell_count = fixture.cell_count();
    let fields = CELL_FIELDS as usize;
    let slots = KEYS_PER_CELL as usize;
    let mut cells = vec![0.0f32; cell_count * fields];
    let mut keys = vec![0u32; cell_count * slots];
    let mut tags = vec![UNTAGGED; cell_count * slots];
    let mut state = prior.to_vec();

    if stream_start {
        state.fill(0.0);
    }

    for cell in 0..cell_count {
        let cell_x = cell as u32 % fixture.cells_x();
        let cell_y = cell as u32 / fixture.cells_x();
        let out = &mut cells[cell * fields..(cell + 1) * fields];
        let cell_keys = &mut keys[cell * slots..(cell + 1) * slots];
        let cell_tags = &mut tags[cell * slots..(cell + 1) * slots];
        let history = &mut state[cell * STATE_FIELDS as usize..(cell + 1) * STATE_FIELDS as usize];

        let centre = read_block(fixture, fixture.centre_slot, cell_x, cell_y, [0, 0]);
        let luma = centre.iter().sum::<f64>() / PIXELS as f64;
        let centre_fit = plane_fit_variance(&centre);
        let readings: Vec<Option<LagReading>> = (0..LAGS)
            .map(|lag| {
                let neighbour = lag_neighbour(fixture.lag_neighbours, lag)?;
                let reading = lag_reading(fixture, &centre, neighbour, cell_x, cell_y);
                Some(reading)
            })
            .collect();

        let mut pool_sum = centre_fit;
        let mut pool_count = 1.0;
        let mut valid = 0;
        let mut smallest = f64::INFINITY;
        for (lag, reading) in readings.iter().enumerate() {
            let Some(reading) = reading else {
                out[CELL_E as usize + lag] = f32::NAN;
                out[CELL_OK as usize + lag] = 0.0;
                continue;
            };

            out[CELL_E as usize + lag] = reading.variance as f32;
            out[CELL_OK as usize + lag] = if reading.ok { 1.0 } else { 0.0 };
            pool_sum += reading.aligned_fit;
            pool_count += 1.0;

            if reading.ok {
                valid += 1;
                smallest = smallest.min(reading.variance);
            }
        }

        let estimates = [LAG_PREVIOUS as usize, LAG_NEXT as usize];
        let mut current_sum = 0.0;
        let mut current_count = 0.0;
        let mut texture_sum = 0.0;
        let mut flatness_sum = 0.0;
        let mut pair_count = 0.0;
        for lag in estimates {
            let Some(reading) = readings[lag].as_ref() else {
                continue;
            };

            let texture = (reading.pair_fit - reading.variance / 2.0).max(0.0);
            texture_sum += texture;
            flatness_sum += reading.flatness;
            pair_count += 1.0;

            if reading.ok {
                current_sum += reading.variance;
                current_count += 1.0;
            }
        }

        let previous = readings[LAG_PREVIOUS as usize].as_ref();
        let next = readings[LAG_NEXT as usize].as_ref();
        let first = previous.or(next);
        let has_pairs = pair_count > 0.0;
        let texture = texture_sum / f64::max(pair_count, 1.0);
        let pair_flatness = flatness_sum / f64::max(pair_count, 1.0);

        let moved = previous.is_some_and(|reading| reading.moved);
        let history_mean = f64::from(history[0]);
        let stored_count = f64::from(history[1]);
        let history_count = if moved { 0.0 } else { stored_count };
        let current = current_sum / f64::max(current_count, 1.0);
        let count = f64::min(current_count + history_count, f64::from(READING_CAP));
        let blended_weight = current_count + history_count;
        let blended_total = current_count * current + history_count * history_mean;
        let blended = blended_total / blended_weight.max(1.0);

        let (cb, cr) = cell_chroma(fixture, cell_x, cell_y);
        let table = table_level(fixture, luma, cb, cr);
        let level = if count == 0.0 {
            table
        } else {
            let numerator = count * blended + table * table;
            (numerator / (count + 1.0)).sqrt()
        };

        let sigma_codes = raw_sigma(fixture) * f64::from(CODE_RANGE);
        let flat_limit = f64::max(0.5 * sigma_codes * sigma_codes, 1.0);
        let first_variance = first.map(|reading| reading.variance);
        let texture_ratio = first_variance.map(|variance| texture / variance.max(1.0e-4));
        let textured = texture_ratio.is_none_or(|ratio| ratio > 0.3);
        let calm = count >= 2.0 && pair_flatness <= flat_limit && !textured;
        let consistent = calm && valid >= 3 && smallest > 0.0;
        let pool = pool_sum / pool_count;

        out[CELL_V as usize] = if current_count > 0.0 {
            current as f32
        } else {
            f32::NAN
        };
        out[CELL_N as usize] = count as f32;
        out[CELL_W as usize] = level as f32;
        out[CELL_A as usize] = centre_fit as f32;
        out[CELL_APOOL as usize] = pool as f32;
        out[CELL_TEX as usize] = if has_pairs { texture as f32 } else { f32::NAN };
        out[CELL_EFIRST as usize] = first_variance.map_or(f32::NAN, |variance| variance as f32);
        out[CELL_CALM as usize] = if calm { 1.0 } else { 0.0 };
        out[CELL_CC as usize] = if consistent { 1.0 } else { 0.0 };
        out[CELL_LUMA as usize] = luma as f32;
        out[CELL_CB as usize] = cb as f32;
        out[CELL_CR as usize] = cr as f32;
        out[CELL_CAP as usize] = f32::NAN;
        for lag in 0..LAGS {
            out[CELL_P as usize + lag] = f32::NAN;
        }

        for (lag, reading) in readings.iter().enumerate() {
            let Some(reading) = reading else {
                continue;
            };

            if consistent && reading.ok {
                let variance = reading.variance as f32;
                cell_keys[lag] = order_key_host(variance);
                cell_tags[lag] = lag as u32;
            }
        }

        let spatial = calm && current_count > 0.0 && pool > 0.0 && current > 0.0;
        if spatial {
            let ratio = (current / pool) as f32;
            cell_keys[SPATIAL_TAG as usize] = order_key_host(ratio);
            cell_tags[SPATIAL_TAG as usize] = SPATIAL_TAG;
        }

        if moved {
            history[1] = 0.0;
        } else if current_count > 0.0 {
            let raised = f64::min(history_count + 1.0, f64::from(READING_CAP));
            let weight = 1.0 / raised;
            history[0] = (history_mean + (current - history_mean) * weight) as f32;
            history[1] = raised as f32;
        }
    }

    Readings {
        cells,
        keys,
        tags,
        state,
    }
}
