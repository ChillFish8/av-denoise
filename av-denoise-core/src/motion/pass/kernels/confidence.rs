use cubecl::prelude::*;

use crate::motion::pass::params::{FINE, V_FLOOR};

/// The pixels of one fine block.
const FINE_PIXELS: f32 = (FINE.block * FINE.block) as f32;

/// How far one fine block's match cost sits inside the grain's spread, between -1 and 1.
///
/// The excess `e` is the cost above two blocks of grain, `2 * v * n`, and the margin `t` is
/// `recalc_k * v * sqrt(8 * n * area)`, the recalculation's own margin. The confidence is
/// `(t² - e²) / (t² + e²)`, with `v` no lower than [V_FLOOR]. It is 1 for a match at the grain
/// level, 0 where the excess reaches the margin and 0 on a lag whose `cut` word is set. A match with
/// no excess and no margin reads 1.
#[cube]
pub fn block_confidence(cost: f32, v: f32, area: f32, cut: u32, recalc_k: f32) -> f32 {
    let v = f32::max(v, V_FLOOR);
    let excess = f32::max(cost - 2.0f32 * v * FINE_PIXELS, 0.0f32);
    let spread = f32::sqrt(8.0f32 * FINE_PIXELS * area);
    let margin = recalc_k * v * spread;
    let margin_square = margin * margin;
    let excess_square = excess * excess;
    let total = margin_square + excess_square;
    let safe_total = f32::max(total, f32::MIN_POSITIVE);
    let ratio = (margin_square - excess_square) / safe_total;
    let confidence = select(total > 0.0f32, ratio, 1.0f32);

    select(cut != 0u32, 0.0f32, confidence)
}

/// Host mirror of [block_confidence].
#[cfg(test)]
pub(crate) fn block_confidence_host(cost: f32, v: f32, area: f32, cut: u32, recalc_k: f32) -> f32 {
    if cut != 0 {
        return 0.0;
    }

    let v = v.max(V_FLOOR);
    let excess = (cost - 2.0 * v * FINE_PIXELS).max(0.0);
    let spread = (8.0 * FINE_PIXELS * area).sqrt();
    let margin = recalc_k * v * spread;
    let margin_square = margin * margin;
    let excess_square = excess * excess;
    let total = margin_square + excess_square;
    if total <= 0.0 {
        return 1.0;
    }

    (margin_square - excess_square) / total
}
