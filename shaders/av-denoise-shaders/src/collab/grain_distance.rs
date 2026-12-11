use crate::helpers::{ffma, read_unchecked, sync_cube, write_unchecked};
use crate::noise::GRAIN_LAGS;

/// [GRAIN_LAGS](crate::noise::GRAIN_LAGS) as a signed lag.
const LAGS: i32 = GRAIN_LAGS as i32;

/// The horizontal half of a grain lag, shared by every candidate in one column.
#[derive(Clone, Copy)]
pub struct GrainColumn {
    /// `|dx|` clamped to the last lag.
    pub offset: u32,
    /// The grain unit, or 0 when `|dx|` is past the last lag.
    pub unit: f32,
}

/// The vertical half of a grain lag.
#[derive(Clone, Copy)]
struct GrainRow {
    /// `|dy|` clamped to the last lag, times the table's row length.
    offset: u32,
    /// Whether `|dy|` is inside the table.
    inside: bool,
}

/// Per-reference grain matching state carried by a centre search.
#[derive(Clone, Copy)]
pub struct GrainCursor {
    /// Reference patch top-left x coordinate.
    pub rx: u32,
    /// Reference patch top-left y coordinate.
    pub ry: u32,
    /// Grain share per unit autocovariance.
    pub grain_unit: f32,
    /// Grain share at lag 0.
    pub grain_zero: f32,
}

/// The grain share of one unit of autocovariance, under the search's distance `scale`.
#[inline(always)]
pub fn grain_share_unit(scale: f32) -> f32 {
    128.0 * scale
}

/// The grain share at lag 0, `unit * R(0, 0)`, or 0 unless `grain_matching` is set.
#[inline(always)]
pub fn lag_zero_share(autocov: &[f32], unit: f32, grain_matching: bool) -> f32 {
    if grain_matching {
        let r0 = read_unchecked(autocov, 0);
        unit * r0
    } else {
        0.0
    }
}

/// The [GrainColumn] of horizontal lag `dx`.
#[inline(always)]
fn grain_column(dx: i32, unit: f32) -> GrainColumn {
    let abs_x = if dx < 0 { -dx } else { dx };
    let inside = abs_x < LAGS;
    let clamped = abs_x.min(LAGS - 1);
    let offset = clamped as u32;
    let column_unit = if inside { unit } else { 0.0 };

    GrainColumn {
        offset,
        unit: column_unit,
    }
}

/// The [GrainRow] of vertical lag `dy`.
#[inline(always)]
fn grain_row(dy: i32) -> GrainRow {
    let abs_y = if dy < 0 { -dy } else { dy };
    let inside = abs_y < LAGS;
    let clamped = abs_y.min(LAGS - 1);
    let offset = clamped as u32 * GRAIN_LAGS;

    GrainRow { offset, inside }
}

/// The autocovariance at `column_offset` in `row`, or 0 when the row is past the last lag.
#[inline(always)]
fn row_autocov(autocov: &[f32], row: GrainRow, column_offset: u32) -> f32 {
    let index = row.offset + column_offset;
    let table_value = read_unchecked(autocov, index);

    if row.inside { table_value } else { 0.0 }
}

/// `distance` less the grain share, from the column's unit and the lag's autocovariance `lagged`.
#[inline(always)]
fn unshare_grain(distance: f32, column: GrainColumn, lagged: f32, zero_share: f32) -> f32 {
    let unshared = distance - zero_share;
    ffma(column.unit, lagged, unshared)
}

/// The [GrainColumn] of the centre candidates at `candidate_x`.
#[inline(always)]
pub fn centre_grain_column(candidate_x: u32, cursor: GrainCursor) -> GrainColumn {
    let dx = candidate_x as i32 - cursor.rx as i32;
    grain_column(dx, cursor.grain_unit)
}

/// Removes the grain's expected share from a centre-frame candidate distance.
///
/// Lags past 7 on either axis read zero covariance.
#[inline(always)]
pub fn grain_corrected_distance(
    distance: f32,
    dx: i32,
    dy: i32,
    autocov: &[f32],
    unit: f32,
    zero_share: f32,
) -> f32 {
    let column = grain_column(dx, unit);
    let row = grain_row(dy);
    let lagged = row_autocov(autocov, row, column.offset);

    unshare_grain(distance, column, lagged, zero_share)
}

/// [grain_corrected_distance] for the centre candidate at `(candidate_x, candidate_y)`.
///
/// Passes `scored` through unless `grain_matching` is set.
#[inline(always)]
pub fn centre_grain_distance(
    scored: f32,
    candidate_x: u32,
    candidate_y: u32,
    cursor: GrainCursor,
    autocov: &[f32],
    grain_matching: bool,
) -> f32 {
    if !grain_matching {
        return scored;
    }

    let column = centre_grain_column(candidate_x, cursor);
    let dy = candidate_y as i32 - cursor.ry as i32;
    let row = grain_row(dy);
    let lagged = row_autocov(autocov, row, column.offset);

    unshare_grain(scored, column, lagged, cursor.grain_zero)
}

/// Fills `rows` with the autocovariance row of each step down a `2 * spatial_radius + 1` span from
/// `top`, with rows past `bottom` clamped to it.
///
/// Every lane of the workgroup must call this with the same `top`, `bottom`, `ry` and
/// `grain_matching`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a loop bound, index or buffer the centre search already holds"
)]
pub fn fill_step_rows<const N: usize>(
    rows: &mut [f32; N],
    top: u32,
    bottom: u32,
    ry: u32,
    autocov: &[f32],
    spatial_radius: u32,
    grain_matching: bool,
    local_index: u32,
    workgroup_threads: u32,
) {
    if grain_matching {
        let len = (2 * spatial_radius + 1) * GRAIN_LAGS;
        let mut index = local_index;

        if index < len {
            loop {
                let step = index / GRAIN_LAGS;
                let column_offset = index % GRAIN_LAGS;
                let wanted_y = top + step;
                let candidate_y = wanted_y.min(bottom);
                let dy = candidate_y as i32 - ry as i32;
                let row = grain_row(dy);
                let value = row_autocov(autocov, row, column_offset);
                write_unchecked(rows, index, value);

                index += workgroup_threads;
                if index >= len {
                    break;
                }
            }
        }

        sync_cube();
    }
}

/// [centre_grain_distance] for a candidate in `column`, at `step` of the rows [fill_step_rows]
/// wrote.
#[inline(always)]
pub fn step_grain_distance<const N: usize>(
    scored: f32,
    column: GrainColumn,
    rows: &[f32; N],
    grain_zero: f32,
    step: u32,
    grain_matching: bool,
) -> f32 {
    if !grain_matching {
        return scored;
    }

    let index = step * GRAIN_LAGS + column.offset;
    let lagged = read_unchecked(rows, index);

    unshare_grain(scored, column, lagged, grain_zero)
}
