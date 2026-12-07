use cubecl::prelude::*;

use super::shape::{SearchCursor, SearchShape};
use crate::noise::GRAIN_LAGS;

/// [GRAIN_LAGS](crate::noise::GRAIN_LAGS) as a signed lag.
const LAGS: i32 = GRAIN_LAGS as i32;

/// The grain share of one unit of autocovariance, under the search's distance `scale`.
///
/// Two patches in one frame differ by grain with an expected squared sum of `128` times the drop in
/// autocovariance between their lag and lag 0.
#[cube]
pub(crate) fn grain_share_unit(scale: f32) -> f32 {
    128.0f32 * scale
}

/// The grain share at lag 0, `unit * R(0, 0)`, or 0 unless `shape.grain_matching` is set.
#[cube]
pub(crate) fn lag_zero_share(autocov: &[f32], unit: f32, #[comptime] shape: SearchShape) -> f32 {
    let mut share = 0.0f32;

    if comptime!(shape.grain_matching) {
        share = unit * autocov[0];
    }

    share
}

/// The horizontal half of a grain lag, shared by every candidate in one column.
#[derive(CubeType, Clone, Copy)]
pub(crate) struct GrainColumn {
    /// `|dx|` clamped to the last lag.
    pub(crate) offset: u32,
    /// The grain unit, or 0 when `|dx|` is past the last lag.
    pub(crate) unit: f32,
}

/// The vertical half of a grain lag.
#[derive(CubeType, Clone, Copy)]
struct GrainRow {
    /// `|dy|` clamped to the last lag, times the table's row length.
    offset: u32,
    /// Whether `|dy|` is inside the table.
    inside: bool,
}

/// The [GrainColumn] of horizontal lag `dx`.
#[cube]
fn grain_column(dx: i32, unit: f32) -> GrainColumn {
    let abs_x = select(dx < 0, -dx, dx);
    let inside = abs_x < LAGS;
    let clamped = i32::min(abs_x, LAGS - 1);
    let offset = clamped as u32;
    let unit = select(inside, unit, 0.0f32);

    GrainColumn { offset, unit }
}

/// The [GrainRow] of vertical lag `dy`.
#[cube]
fn grain_row(dy: i32) -> GrainRow {
    let abs_y = select(dy < 0, -dy, dy);
    let inside = abs_y < LAGS;
    let clamped = i32::min(abs_y, LAGS - 1);
    let offset = clamped as u32 * GRAIN_LAGS;

    GrainRow { offset, inside }
}

/// The autocovariance at `column` in `row`, or 0 when the row is past the last lag.
#[cube]
fn row_autocov(autocov: &[f32], row: &GrainRow, column_offset: u32) -> f32 {
    let index = row.offset + column_offset;
    let table_value = autocov[index as usize];

    select(row.inside, table_value, 0.0f32)
}

/// `distance` less the grain share, from the column's unit and the lag's autocovariance `lagged`.
#[cube]
fn unshare_grain(distance: f32, column: &GrainColumn, lagged: f32, zero_share: f32) -> f32 {
    let unshared = distance - zero_share;
    unshared + column.unit * lagged
}

/// The [GrainColumn] of the centre candidates at `candidate_x`.
#[cube]
pub(crate) fn centre_grain_column(candidate_x: u32, cursor: &SearchCursor) -> GrainColumn {
    let dx = candidate_x as i32 - cursor.rx as i32;
    grain_column(dx, cursor.grain_unit)
}

/// Removes the grain's expected share from a centre-frame candidate distance.
///
/// The share is `zero_share - unit * R(|dx|, |dy|)`, where `R` is the autocovariance in `autocov`
/// at index `|dy| * 8 + |dx|`. `unit` comes from [grain_share_unit] and `zero_share` from
/// [lag_zero_share]. Lags past 7 on either axis read zero covariance.
#[cube]
pub(crate) fn grain_corrected_distance(
    distance: f32,
    dx: i32,
    dy: i32,
    autocov: &[f32],
    unit: f32,
    zero_share: f32,
) -> f32 {
    let column = grain_column(dx, unit);
    let row = grain_row(dy);
    let lagged = row_autocov(autocov, &row, column.offset);

    unshare_grain(distance, &column, lagged, zero_share)
}

/// [grain_corrected_distance] for the centre candidate at `(candidate_x, candidate_y)`, with the
/// grain terms the cursor carries.
///
/// It passes `scored` through unless `shape.grain_matching` is set.
#[cube]
pub(crate) fn centre_grain_distance(
    scored: f32,
    candidate_x: u32,
    candidate_y: u32,
    cursor: &SearchCursor,
    autocov: &[f32],
    #[comptime] shape: SearchShape,
) -> f32 {
    let mut corrected = scored;

    if comptime!(shape.grain_matching) {
        let column = centre_grain_column(candidate_x, cursor);
        let dy = candidate_y as i32 - cursor.ry as i32;
        let row = grain_row(dy);
        let lagged = row_autocov(autocov, &row, column.offset);
        corrected = unshare_grain(scored, &column, lagged, cursor.grain_zero);
    }

    corrected
}

/// Words of the table [fill_step_rows] writes, or 1 unless `shape.grain_matching` is set.
pub(crate) fn step_rows_len(shape: SearchShape) -> u32 {
    if shape.grain_matching {
        let span = 2 * shape.spatial_radius + 1;
        span * GRAIN_LAGS
    } else {
        1
    }
}

/// Fills `rows` with the autocovariance row of each step down a `2 * spatial_radius + 1` span from
/// `top`, with rows past `bottom` clamped to it.
///
/// Every lane of the cube must call it with the same `top`, `bottom` and `cursor.ry`. It does
/// nothing unless `shape.grain_matching` is set.
#[cube]
pub(crate) fn fill_step_rows(
    rows: &mut Shared<[f32]>,
    top: u32,
    bottom: u32,
    cursor: &SearchCursor,
    autocov: &[f32],
    #[comptime] shape: SearchShape,
) {
    if comptime!(shape.grain_matching) {
        let len = comptime!(step_rows_len(shape));
        let mut index = UNIT_POS_X;

        while index < len {
            let step = index / GRAIN_LAGS;
            let column_offset = index % GRAIN_LAGS;
            let wanted_y = top + step;
            let candidate_y = u32::min(wanted_y, bottom);
            let dy = candidate_y as i32 - cursor.ry as i32;
            let row = grain_row(dy);
            rows[index as usize] = row_autocov(autocov, &row, column_offset);
            index += CUBE_DIM_X;
        }

        sync_cube();
    }
}

/// [centre_grain_distance] for a candidate in `column`, at step `step` of the rows
/// [fill_step_rows] wrote.
#[cube]
pub(crate) fn step_grain_distance(
    scored: f32,
    column: &GrainColumn,
    rows: &Shared<[f32]>,
    cursor: &SearchCursor,
    #[comptime] step: u32,
    #[comptime] shape: SearchShape,
) -> f32 {
    let mut corrected = scored;

    if comptime!(shape.grain_matching) {
        let index = comptime!(step * GRAIN_LAGS) + column.offset;
        let lagged = rows[index as usize];
        corrected = unshare_grain(scored, column, lagged, cursor.grain_zero);
    }

    corrected
}
