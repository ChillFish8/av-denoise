use crate::nl4d::cell_map::fields::{
    CALIBRATION_TAG,
    CELL_APOOL,
    CELL_CAP,
    CELL_CB,
    CELL_CC,
    CELL_CR,
    CELL_E,
    CELL_EFIRST,
    CELL_FIELDS,
    CELL_LUMA,
    CELL_OK,
    CELL_P,
    CELL_TEX,
    CELL_V,
    CELL_W,
    LAG_COUNT,
    MINIMUM_TAG,
    POOL_KEYS_PER_CELL,
    POOL_MIN_COUNT,
    READINGS_MIN_COUNT,
    SPATIAL_TAG,
};
use crate::noise::select::{RankRule, UNTAGGED, key_value_host, order_key_host};

const LAGS: usize = LAG_COUNT as usize;
const FIELDS: usize = CELL_FIELDS as usize;

/// What the pool step writes, the cells with their pooled lags and the pool batch's keys.
pub(super) struct Pooled {
    pub(super) cells: Vec<f32>,
    pub(super) keys: Vec<u32>,
    pub(super) tags: Vec<u32>,
}

/// The lower median of the keys tagged `tag`, or `None` with fewer than `min_count` of them.
pub(super) fn host_median(keys: &[u32], tags: &[u32], tag: u32, min_count: u32) -> Option<f32> {
    let mut values: Vec<f32> = keys
        .iter()
        .zip(tags)
        .filter(|&(_, &key_tag)| key_tag == tag)
        .map(|(&key, _)| key_value_host(key))
        .collect();

    if values.len() < min_count as usize {
        return None;
    }

    values.sort_by(f32::total_cmp);
    let rank = RankRule::MedianLow.rank(values.len() as u32);

    Some(values[rank as usize])
}

/// Each lag's median over the frame's mean median, or 1 for a lag with no median above 0.
fn lag_levels(keys: &[u32], tags: &[u32]) -> [f64; LAGS] {
    let medians: [Option<f64>; LAGS] = std::array::from_fn(|lag| {
        let median = host_median(keys, tags, lag as u32, READINGS_MIN_COUNT)?;
        let value = f64::from(median);
        (value > 0.0).then_some(value)
    });
    let resolved: Vec<f64> = medians.iter().flatten().copied().collect();

    if resolved.is_empty() {
        return [1.0; LAGS];
    }

    let mean = resolved.iter().sum::<f64>() / resolved.len() as f64;

    medians.map(|median| median.map_or(1.0, |value| value / mean))
}

fn cell_value(cells: &[f32], cell: usize, field: u32) -> f64 {
    let value = cells[cell * FIELDS + field as usize];

    f64::from(value)
}

/// The host's pool step over `cells`, with the readings batch's `keys` and `tags`.
pub(super) fn host_pool(cells: &[f32], keys: &[u32], tags: &[u32], width: u32, height: u32) -> Pooled {
    let cells_x = width.div_ceil(8) as i64;
    let cells_y = height.div_ceil(8) as i64;
    let cell_count = (cells_x * cells_y) as usize;
    let levels = lag_levels(keys, tags);
    let spatial_median = host_median(keys, tags, SPATIAL_TAG, READINGS_MIN_COUNT);
    let spatial_cal = spatial_median.map_or(1.0, f64::from);
    let slots = POOL_KEYS_PER_CELL as usize;

    let mut out = cells.to_vec();
    let mut pool_keys = vec![0u32; cell_count * slots];
    let mut pool_tags = vec![UNTAGGED; cell_count * slots];

    for cell in 0..cell_count {
        let cell_x = cell as i64 % cells_x;
        let cell_y = cell as i64 / cells_x;
        let luma = cell_value(cells, cell, CELL_LUMA);
        let cb = cell_value(cells, cell, CELL_CB);
        let cr = cell_value(cells, cell, CELL_CR);

        let mut numerators = [0.0f64; LAGS];
        let mut weights = [0.0f64; LAGS];
        for dy in -1..=1i64 {
            for dx in -1..=1i64 {
                let neighbour_x = cell_x + dx;
                let neighbour_y = cell_y + dy;
                let inside_x = (0..cells_x).contains(&neighbour_x);
                let inside_y = (0..cells_y).contains(&neighbour_y);
                if !inside_x || !inside_y {
                    continue;
                }

                let neighbour = (neighbour_y * cells_x + neighbour_x) as usize;
                let luma_gap = (cell_value(cells, neighbour, CELL_LUMA) - luma) / 6.0;
                let cb_gap = (cell_value(cells, neighbour, CELL_CB) - cb) / 3.0;
                let cr_gap = (cell_value(cells, neighbour, CELL_CR) - cr) / 3.0;
                let guide_square = luma_gap * luma_gap + cb_gap * cb_gap + cr_gap * cr_gap;
                let distance_square = (dx * dx + dy * dy) as f64;
                let weight = (-0.5 * distance_square).exp() * (-0.5 * guide_square).exp();

                for lag in 0..LAGS {
                    let ok = cell_value(cells, neighbour, CELL_OK + lag as u32) != 0.0;
                    if !ok {
                        continue;
                    }

                    let variance = cell_value(cells, neighbour, CELL_E + lag as u32);
                    numerators[lag] += weight * variance / levels[lag];
                    weights[lag] += weight;
                }
            }
        }

        let pooled: [Option<f64>; LAGS] = std::array::from_fn(|lag| {
            let valid = weights[lag] > 0.5;
            valid.then(|| numerators[lag] / weights[lag])
        });
        for (lag, value) in pooled.iter().enumerate() {
            out[cell * FIELDS + CELL_P as usize + lag] = value.map_or(f32::NAN, |value| value as f32);
        }

        let pool = cell_value(cells, cell, CELL_APOOL) * spatial_cal;
        out[cell * FIELDS + CELL_APOOL as usize] = pool as f32;

        let valid: Vec<f64> = pooled.iter().flatten().copied().collect();
        if valid.is_empty() {
            continue;
        }

        let smallest = valid.iter().copied().fold(f64::INFINITY, f64::min);
        let mean = valid.iter().sum::<f64>() / valid.len() as f64;
        let consistent = cell_value(cells, cell, CELL_CC) != 0.0;
        if !consistent || smallest <= 0.0 {
            continue;
        }

        let minimum_ratio = (smallest / mean) as f32;
        pool_keys[cell * slots + MINIMUM_TAG as usize] = order_key_host(minimum_ratio);
        pool_tags[cell * slots + MINIMUM_TAG as usize] = MINIMUM_TAG;

        let reading = cell_value(cells, cell, CELL_V);
        if reading.is_finite() {
            let calibration_ratio = (reading / mean) as f32;
            pool_keys[cell * slots + CALIBRATION_TAG as usize] = order_key_host(calibration_ratio);
            pool_tags[cell * slots + CALIBRATION_TAG as usize] = CALIBRATION_TAG;
        }
    }

    Pooled {
        cells: out,
        keys: pool_keys,
        tags: pool_tags,
    }
}

/// The host's map from pooled `cells`, with the pool batch's `keys` and `tags`.
///
/// `lag_frames` counts the lags of the pass that have a frame.
pub(super) fn host_finish(
    cells: &[f32],
    keys: &[u32],
    tags: &[u32],
    lag_frames: u32,
    guard_on: bool,
    cell_count: usize,
) -> Vec<f32> {
    let minimum_median = host_median(keys, tags, MINIMUM_TAG, POOL_MIN_COUNT);
    let calibration_median = host_median(keys, tags, CALIBRATION_TAG, POOL_MIN_COUNT);
    let calibration = calibration_median.map_or(1.0, f64::from);
    let default_minimum = if lag_frames == 1 { 1.0 } else { 0.85 };
    let minimum = minimum_median.map_or(default_minimum, f64::from);

    (0..cell_count)
        .map(|cell| {
            let pooled: Vec<f64> = (0..LAG_COUNT)
                .map(|lag| cell_value(cells, cell, CELL_P + lag))
                .filter(|value| value.is_finite())
                .collect();

            let reading = cell_value(cells, cell, CELL_V);
            let smallest = pooled.iter().copied().fold(f64::INFINITY, f64::min);
            let lag_level = if pooled.is_empty() {
                reading
            } else {
                smallest / minimum * calibration
            };

            let level = cell_value(cells, cell, CELL_W);
            let pool = cell_value(cells, cell, CELL_APOOL);
            let texture = cell_value(cells, cell, CELL_TEX);
            let first = cell_value(cells, cell, CELL_EFIRST);
            let textured = texture / first.max(1.0e-4) > 0.3;
            let spatial = pool - lag_level > 0.5 * lag_level;
            let structured = textured || spatial;

            let lag_cap = lag_level.min(pool).sqrt();
            let usable_cap = lag_level.is_finite() && lag_cap > 0.02;
            let cap_level = if usable_cap { lag_cap } else { level };
            let measured = if structured { level.min(cap_level) } else { level };

            let cap = cell_value(cells, cell, CELL_CAP);
            let value = if guard_on && cap.is_finite() {
                measured.min(cap)
            } else {
                measured
            };

            if value.is_finite() && value > 0.0 {
                value as f32
            } else {
                f32::NAN
            }
        })
        .collect()
}
