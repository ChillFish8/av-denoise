use cubecl::prelude::*;

use super::shape::{SearchCursor, SearchShape};
use crate::noise::GRAIN_LAGS;

/// [GRAIN_LAGS](crate::noise::GRAIN_LAGS) as a signed lag.
const LAGS: i32 = GRAIN_LAGS as i32;

/// Removes the grain's expected share from a centre-frame candidate distance.
///
/// Two patches `(dx, dy)` apart in one frame differ by grain with an expected squared sum of
/// `128 * (R(0, 0) - R(|dx|, |dy|))`, where `R` is the autocovariance in `autocov` at index
/// `|dy| * 8 + |dx|`. `scale` is the distance scale the search applies. Lags past 7 on either axis
/// read zero covariance.
#[cube]
pub(crate) fn grain_corrected_distance(distance: f32, dx: i32, dy: i32, autocov: &[f32], scale: f32) -> f32 {
    let abs_x = select(dx < 0, -dx, dx);
    let abs_y = select(dy < 0, -dy, dy);
    let inside = abs_x < LAGS && abs_y < LAGS;

    let clamped_x = i32::min(abs_x, LAGS - 1);
    let clamped_y = i32::min(abs_y, LAGS - 1);
    let index = clamped_y * LAGS + clamped_x;
    let table_value = autocov[index as usize];
    let lagged = select(inside, table_value, 0.0f32);
    let lag_zero = autocov[0];

    let grain_share = 128.0f32 * scale * (lag_zero - lagged);
    distance - grain_share
}

/// [grain_corrected_distance] for the centre candidate at `(candidate_x, candidate_y)`.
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
        let dx = candidate_x as i32 - cursor.rx as i32;
        let dy = candidate_y as i32 - cursor.ry as i32;
        corrected = grain_corrected_distance(scored, dx, dy, autocov, cursor.scale);
    }

    corrected
}
