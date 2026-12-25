#![cfg(any(feature = "vulkan", feature = "metal"))]

use std::f32::consts::{FRAC_1_SQRT_2, PI};

use crate::grain::consts::{
    AUTOCOV_LEN,
    BUCKETS_PER_GROUP,
    CELL,
    CHUNK_FRAMES,
    CLIP_HIGH,
    CLIP_LOW,
    CONF_MIN,
    FLAT_RANGE,
    GROUPED_AUTOCOV_LEN,
    LAG_COUNT,
    LAGS,
    LUMA_HIGH,
    LUMA_LOW,
    STD_MIN,
};
use crate::grain::fit::bucket_of;

const HALO_X: i32 = 6;
const TILE_W: usize = 20;
const TILE_H: usize = 11;
const TILE_LEN: usize = TILE_W * TILE_H;
const SHIFT_MARGIN: i32 = 2;
const SHIFT_W: usize = 25;
const SHIFT_H: usize = 15;
const TAP_EPSILON: f32 = 1.0e-6;

const MAX_CLEAN_SLOPE: f32 = 1.0 / 255.0;
const MEASURE_PLANE_AREA: f32 = 375.0;
const MEASURE_PLANE_SS_U: f32 = 19_500.0;
const MEASURE_PLANE_SS_V: f32 = 7_000.0;
const MEASURE_CLEAN_STD_MULT: f32 = 0.65;
const MEASURE_CLEAN_RANGE_MULT: f32 = 4.5;
const MEASURE_LINE_RANGE_MULT: f32 = 1.40;
const SPATIAL_SUM_STD_MULT: f32 = 1.55;

/// One completed frame's inputs, each pixel holding `channels` interleaved samples.
pub(super) struct MirrorFrame<'a> {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    /// The channel every sample is read from.
    pub channel: u32,
    /// Whether a cell's mean must sit inside the luma band to count.
    pub luma_band: bool,
    pub source_t: &'a [f32],
    pub source_next: &'a [f32],
    pub out_t: &'a [f32],
    /// `(dx, dy)` per motion block for `t` to `t + 1`.
    pub source_mv: &'a [(f32, f32)],
    pub source_conf: &'a [f32],
    pub blocks_x: u32,
    pub blocks_y: u32,
    pub step: u32,
    pub has_source: bool,
    pub sigma_hint: f32,
}

pub(super) struct MirrorRecord {
    /// One autocovariance record per strength group.
    pub autocov: Vec<f64>,
}

struct BlockStats {
    mean: f32,
    std: f32,
}

fn block_of(frame: &MirrorFrame, cell_x: u32, cell_y: u32) -> usize {
    let block_x = (cell_x * CELL / frame.step).min(frame.blocks_x - 1);
    let block_y = (cell_y * CELL / frame.step).min(frame.blocks_y - 1);
    (block_y * frame.blocks_x + block_x) as usize
}

fn clamp_coord(value: i32, limit: u32) -> u32 {
    value.clamp(0, limit as i32 - 1) as u32
}

/// The index of the measured channel's sample at pixel `(x, y)`.
fn sample_index(frame: &MirrorFrame, x: u32, y: u32) -> usize {
    let pixel = y * frame.width + x;
    (pixel * frame.channels + frame.channel) as usize
}

fn clamped_sample(frame: &MirrorFrame, plane: &[f32], x: i32, y: i32) -> f32 {
    let cx = clamp_coord(x, frame.width);
    let cy = clamp_coord(y, frame.height);

    plane[sample_index(frame, cx, cy)]
}

fn in_luma_band(frame: &MirrorFrame, mean: f32) -> bool {
    !frame.luma_band || (mean > LUMA_LOW && mean < LUMA_HIGH)
}

fn periodic_sinc(distance: f32, tile_size: f32) -> f32 {
    if distance.abs() < TAP_EPSILON {
        return 1.0;
    }

    let angle = PI * distance;
    angle.sin() / (tile_size * (angle / tile_size).sin())
}

fn stats_of(values: &[f32]) -> BlockStats {
    let sum: f32 = values.iter().sum();
    let sum_sq: f32 = values.iter().map(|value| value * value).sum();
    let count = values.len() as f32;
    let variance = (sum_sq - sum * sum / count) / (count - 1.0);

    BlockStats {
        mean: sum / count,
        std: variance.max(0.0).sqrt(),
    }
}

/// Adds the cell's lag products from its `20 x 11` grain tile to `record`.
fn add_lag_sums(tile: &[f32; TILE_LEN], mean: f32, record: &mut [f64]) {
    for py in 0..CELL as usize {
        for px in 0..CELL as usize {
            let centre_index = py * TILE_W + px + HALO_X as usize;
            let centre = (tile[centre_index] - mean) as f64;

            for (lane, &(dy, dx)) in LAGS.iter().enumerate() {
                let ny = (py as i32 + dy) as usize;
                let nx = (px as i32 + HALO_X + dx) as usize;
                let neighbour = (tile[ny * TILE_W + nx] - mean) as f64;
                record[lane] += centre * neighbour;
            }
        }
    }

    record[LAG_COUNT] += (CELL * CELL) as f64;
}

/// Runs the measure kernel's 4-phase gates and `25 x 15` periodic-sinc shift on one cell.
fn accepted_cell_tile(
    frame: &MirrorFrame,
    cell_x: u32,
    cell_y: u32,
) -> Option<([f32; TILE_LEN], BlockStats)> {
    let cells_x = frame.width / CELL;
    let cells_y = frame.height / CELL;
    let interior = cell_x >= 1 && cell_x + 2 <= cells_x && cell_y + 2 <= cells_y;
    let block = block_of(frame, cell_x, cell_y);
    let (mv_x, mv_y) = frame.source_mv[block];
    if !frame.has_source
        || !interior
        || frame.source_conf[block] < CONF_MIN
        || !mv_x.is_finite()
        || !mv_y.is_finite()
    {
        return None;
    }

    let origin_x = (cell_x * CELL) as i32;
    let origin_y = (cell_y * CELL) as i32;

    // Phase 1: core clean mean plus 25x15 shift-footprint plane-detrended clean flatness,
    // thin-line row/column-mean check, core triangle guard, and slot_t clipping.
    let mut clean_sum = 0.0_f32;
    let mut rem_core_sum = 0.0_f32;
    let mut rem_core_sq = 0.0_f32;
    for dy in 0..CELL as i32 {
        for dx in 0..CELL as i32 {
            let clean_val = clamped_sample(frame, frame.out_t, origin_x + dx, origin_y + dy);
            let curr_val = clamped_sample(frame, frame.source_t, origin_x + dx, origin_y + dy);
            clean_sum += clean_val;
            let rem = curr_val - clean_val;
            rem_core_sum += rem;
            rem_core_sq += rem * rem;
        }
    }
    let clean_mean = clean_sum / (CELL * CELL) as f32;

    let footprint_x = origin_x - (HALO_X + SHIFT_MARGIN);
    let footprint_y = origin_y - SHIFT_MARGIN;
    let mut clean_tile = [0.0_f32; SHIFT_W * SHIFT_H];
    let mut sum_c = 0.0_f32;
    let mut sum_u = 0.0_f32;
    let mut sum_v = 0.0_f32;
    let mut curr_low = f32::INFINITY;
    let mut curr_high = f32::NEG_INFINITY;
    for sy in 0..SHIFT_H {
        let coord_v = sy as f32 - 7.0;
        for sx in 0..SHIFT_W {
            let coord_u = sx as f32 - 12.0;
            let clean = clamped_sample(
                frame,
                frame.out_t,
                footprint_x + sx as i32,
                footprint_y + sy as i32,
            );
            let curr = clamped_sample(
                frame,
                frame.source_t,
                footprint_x + sx as i32,
                footprint_y + sy as i32,
            );
            clean_tile[sy * SHIFT_W + sx] = clean;
            sum_c += clean;
            sum_u += coord_u * clean;
            sum_v += coord_v * clean;
            curr_low = curr_low.min(curr);
            curr_high = curr_high.max(curr);
        }
    }
    let plane_a = sum_c / MEASURE_PLANE_AREA;
    let plane_b = sum_u / MEASURE_PLANE_SS_U;
    let plane_c = sum_v / MEASURE_PLANE_SS_V;

    let mut resid_low = f32::INFINITY;
    let mut resid_high = f32::NEG_INFINITY;
    let mut resid_sq_sum = 0.0_f32;
    for sy in 0..SHIFT_H {
        let coord_v = sy as f32 - 7.0;
        for sx in 0..SHIFT_W {
            let coord_u = sx as f32 - 12.0;
            let fitted = plane_a + plane_b * coord_u + plane_c * coord_v;
            let resid = clean_tile[sy * SHIFT_W + sx] - fitted;
            clean_tile[sy * SHIFT_W + sx] = resid;
            resid_low = resid_low.min(resid);
            resid_high = resid_high.max(resid);
            resid_sq_sum += resid * resid;
        }
    }

    let mut clean_core_sq = 0.0_f32;
    for dy in 0..CELL as usize {
        for dx in 0..CELL as usize {
            let idx = (dy + SHIFT_MARGIN as usize) * SHIFT_W + (dx + HALO_X as usize + SHIFT_MARGIN as usize);
            let resid = clean_tile[idx];
            clean_core_sq += resid * resid;
        }
    }

    let mut row_lo = f32::INFINITY;
    let mut row_hi = f32::NEG_INFINITY;
    for sy in 0..SHIFT_H {
        let row_mean: f32 = clean_tile[sy * SHIFT_W..(sy + 1) * SHIFT_W].iter().sum::<f32>() / SHIFT_W as f32;
        row_lo = row_lo.min(row_mean);
        row_hi = row_hi.max(row_mean);
    }
    let mut col_lo = f32::INFINITY;
    let mut col_hi = f32::NEG_INFINITY;
    for sx in 0..SHIFT_W {
        let mut col_sum = 0.0_f32;
        for sy in 0..SHIFT_H {
            col_sum += clean_tile[sy * SHIFT_W + sx];
        }
        let col_mean = col_sum / SHIFT_H as f32;
        col_lo = col_lo.min(col_mean);
        col_hi = col_hi.max(col_mean);
    }
    let line_range = (row_hi - row_lo).max(col_hi - col_lo);

    let resid_range = resid_high - resid_low;
    let resid_std = (resid_sq_sum / 372.0).max(0.0).sqrt();
    let clean_core_std = (clean_core_sq / 61.0).max(0.0).sqrt();
    let rem_core_std = ((rem_core_sq - rem_core_sum * rem_core_sum / 64.0) / 63.0)
        .max(0.0)
        .sqrt();
    let slope_ok = plane_b.abs() <= MAX_CLEAN_SLOPE && plane_c.abs() <= MAX_CLEAN_SLOPE;
    let sigma_hint = frame.sigma_hint;
    let noise_ok = sigma_hint > 0.0
        && resid_std <= MEASURE_CLEAN_STD_MULT * sigma_hint
        && clean_core_std <= MEASURE_CLEAN_STD_MULT * sigma_hint
        && (clean_core_std + rem_core_std) <= SPATIAL_SUM_STD_MULT * sigma_hint
        && resid_range < FLAT_RANGE.max(MEASURE_CLEAN_RANGE_MULT * sigma_hint)
        && line_range <= FLAT_RANGE.max(MEASURE_LINE_RANGE_MULT * sigma_hint);
    let halo_flat = slope_ok && (resid_range < FLAT_RANGE || noise_ok);

    if !halo_flat || !in_luma_band(frame, clean_mean) || curr_low < CLIP_LOW || curr_high > CLIP_HIGH {
        return None;
    }

    // Phase 2: warp slot_next onto the 20x11 lag tile using the centre cell's single MV.
    let whole_x = mv_x.round_ties_even() as i32;
    let whole_y = mv_y.round_ties_even() as i32;
    let frac_x = mv_x - whole_x as f32;
    let frac_y = mv_y - whole_y as f32;
    let tile_origin_x = origin_x - HALO_X;
    let tile_origin_y = origin_y;

    let mut tile = [0.0_f32; TILE_LEN];
    let mut next_low = f32::INFINITY;
    let mut next_high = f32::NEG_INFINITY;

    if frac_x.abs() < TAP_EPSILON && frac_y.abs() < TAP_EPSILON {
        for ty in 0..TILE_H {
            for tx in 0..TILE_W {
                let curr_x = tile_origin_x + tx as i32;
                let curr_y = tile_origin_y + ty as i32;
                let curr_val = clamped_sample(frame, frame.source_t, curr_x, curr_y);
                let next_val = clamped_sample(frame, frame.source_next, curr_x + whole_x, curr_y + whole_y);
                next_low = next_low.min(next_val);
                next_high = next_high.max(next_val);
                tile[ty * TILE_W + tx] = (next_val - curr_val) * FRAC_1_SQRT_2;
            }
        }
    } else {
        let shift_origin_x = tile_origin_x + whole_x - SHIFT_MARGIN;
        let shift_origin_y = tile_origin_y + whole_y - SHIFT_MARGIN;
        let mut shift_tile = [0.0_f32; SHIFT_W * SHIFT_H];
        for sy in 0..SHIFT_H {
            let coord_v = sy as f32 - 7.0;
            for sx in 0..SHIFT_W {
                let coord_u = sx as f32 - 12.0;
                let sample = clamped_sample(
                    frame,
                    frame.source_next,
                    shift_origin_x + sx as i32,
                    shift_origin_y + sy as i32,
                );
                next_low = next_low.min(sample);
                next_high = next_high.max(sample);
                shift_tile[sy * SHIFT_W + sx] = sample - (plane_b * coord_u + plane_c * coord_v);
            }
        }

        let mut shift_rows = [0.0_f32; SHIFT_H * TILE_W];
        for sy in 0..SHIFT_H {
            for tx in 0..TILE_W {
                let mut sum = 0.0_f32;
                for sx in 0..SHIFT_W {
                    let distance = (SHIFT_MARGIN + tx as i32 - sx as i32) as f32 + frac_x;
                    let weight = periodic_sinc(distance, SHIFT_W as f32);
                    sum = shift_tile[sy * SHIFT_W + sx].mul_add(weight, sum);
                }
                shift_rows[sy * TILE_W + tx] = sum;
            }
        }

        for ty in 0..TILE_H {
            let shifted_v = (ty as i32 + SHIFT_MARGIN) as f32 - 7.0 + frac_y;
            for tx in 0..TILE_W {
                let shifted_u = (tx as i32 + SHIFT_MARGIN) as f32 - 12.0 + frac_x;
                let mut next_val = 0.0_f32;
                for sy in 0..SHIFT_H {
                    let distance = (SHIFT_MARGIN + ty as i32 - sy as i32) as f32 + frac_y;
                    let weight = periodic_sinc(distance, SHIFT_H as f32);
                    next_val = shift_rows[sy * TILE_W + tx].mul_add(weight, next_val);
                }
                next_val += plane_b * shifted_u + plane_c * shifted_v;
                let curr_val = clamped_sample(
                    frame,
                    frame.source_t,
                    tile_origin_x + tx as i32,
                    tile_origin_y + ty as i32,
                );
                next_low = next_low.min(next_val);
                next_high = next_high.max(next_val);
                tile[ty * TILE_W + tx] = (next_val - curr_val) * FRAC_1_SQRT_2;
            }
        }
    }

    // Phase 3: core 8x8 grain stats and slot_next clipping gate.
    if next_low < CLIP_LOW || next_high > CLIP_HIGH {
        return None;
    }

    let mut core_grain = Vec::with_capacity((CELL * CELL) as usize);
    for py in 0..CELL as usize {
        for px in 0..CELL as usize {
            core_grain.push(tile[py * TILE_W + px + HALO_X as usize]);
        }
    }
    let grain_stats = stats_of(&core_grain);
    if grain_stats.std <= STD_MIN {
        return None;
    }

    Some((tile, grain_stats))
}

/// Runs the measure kernel's maths on the host.
pub(super) fn mirror_measure(frame: &MirrorFrame, edges: &[f32]) -> MirrorRecord {
    let cells_x = frame.width / CELL;
    let cells_y = frame.height / CELL;
    let mut autocov = vec![0.0f64; GROUPED_AUTOCOV_LEN];

    for cell_y in 0..cells_y {
        for cell_x in 0..cells_x {
            if let Some((tile, grain_stats)) = accepted_cell_tile(frame, cell_x, cell_y) {
                let group = bucket_of(grain_stats.std, edges) / BUCKETS_PER_GROUP;
                let record = &mut autocov[group * AUTOCOV_LEN..(group + 1) * AUTOCOV_LEN];
                add_lag_sums(&tile, grain_stats.mean, record);
            }
        }
    }

    MirrorRecord { autocov }
}

/// A luma stream with no motion, each frame with its denoised output.
pub(super) struct StillStream {
    pub width: u32,
    pub height: u32,
    /// The motion block size of the stream's vectors.
    pub step: u32,
    pub sources: Vec<Vec<f32>>,
    pub outputs: Vec<Vec<f32>>,
}

impl StillStream {
    pub fn blocks_x(&self) -> u32 {
        self.width / self.step
    }

    pub fn blocks_y(&self) -> u32 {
        self.height / self.step
    }

    fn blocks(&self) -> usize {
        (self.blocks_x() * self.blocks_y()) as usize
    }
}

/// Runs [mirror_measure] over every frame of `stream`, each block with a zero vector at full
/// confidence, and sums each chunk of `CHUNK_FRAMES` frames.
pub(super) fn mirror_still_chunks(stream: &StillStream, edges: &[f32]) -> Vec<MirrorRecord> {
    let frame_count = stream.sources.len();
    let still_mv = vec![(0.0_f32, 0.0_f32); stream.blocks()];
    let full_conf = vec![1.0f32; stream.blocks()];
    let mut chunks: Vec<MirrorRecord> = Vec::new();

    for index in 0..frame_count {
        let has_source = index + 1 < frame_count;
        let next = if has_source { index + 1 } else { index };
        let frame = MirrorFrame {
            width: stream.width,
            height: stream.height,
            channels: 1,
            channel: 0,
            luma_band: true,
            source_t: &stream.sources[index],
            source_next: &stream.sources[next],
            out_t: &stream.outputs[index],
            source_mv: &still_mv,
            source_conf: &full_conf,
            blocks_x: stream.blocks_x(),
            blocks_y: stream.blocks_y(),
            step: stream.step,
            has_source,
            sigma_hint: 0.0,
        };
        let record = mirror_measure(&frame, edges);

        if index % CHUNK_FRAMES as usize == 0 {
            let empty = MirrorRecord {
                autocov: vec![0.0; GROUPED_AUTOCOV_LEN],
            };
            chunks.push(empty);
        }

        let chunk = chunks.last_mut().expect("a chunk is open");
        for (total, sum) in chunk.autocov.iter_mut().zip(record.autocov) {
            *total += sum;
        }
    }

    chunks
}
