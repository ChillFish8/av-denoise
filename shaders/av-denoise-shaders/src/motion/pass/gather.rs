use spirv_std::glam::UVec3;
use spirv_std::spirv;

use super::{STATS_AREA, STATS_V, V_FLOOR};
use crate::helpers::{ffma, fmax, fsqrt, read_unchecked, write_unchecked};
use crate::noise::STATS_CUT;

/// The words of one [pass_gather_lags] table entry.
const GATHER_WORDS: u32 = 4;

/// The pixels of one fine block, 8 by 8.
const FINE_PIXELS: f32 = 64.0;

/// The pixels the grain spread of one block's match is taken over.
const SPREAD_PIXELS: f32 = 8.0 * FINE_PIXELS;

/// Push constants for [pass_gather_lags].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GatherLagsParams {
    /// The recalculation's margin in grain spreads.
    pub recalc_k: f32,
}

/// Copies one centre's lags into a field per neighbour, with each block's confidence.
///
/// Each neighbour's table entry holds the element offsets of its lag's vectors, costs and stats in
/// the pass ring, then 1 when the lag is live. A neighbour with no live lag gets zero vectors and
/// zero confidence.
///
/// One unit runs per block and the launch has one workgroup row per neighbour.
#[spirv(compute(threads(64)))]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a binding, a builtin or a spec constant"
)]
pub fn pass_gather_lags(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(push_constant)] params: &GatherLagsParams,
    #[spirv(spec_constant(id = 0))] blocks: u32,
    #[spirv(spec_constant(id = 1))] vector_stride: u32,
    #[spirv(spec_constant(id = 2))] confidence_stride: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] vectors: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] costs: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] stats: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] table: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] out_vectors: &mut [i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] out_confidence: &mut [f32],
) {
    let block = global_id.x;
    let neighbour = global_id.y;
    if block >= blocks {
        return;
    }

    let entry = neighbour * GATHER_WORDS;
    let live = read_unchecked(table, entry + 3);
    let out_vector = neighbour * vector_stride + block * 2;
    let out_block = neighbour * confidence_stride + block;

    if live != 0 {
        let vector_base = read_unchecked(table, entry);
        let cost_base = read_unchecked(table, entry + 1);
        let stats_base = read_unchecked(table, entry + 2);
        let source = vector_base + block * 2;
        let cost = read_unchecked(costs, cost_base + block);
        let v_bits = read_unchecked(stats, stats_base + STATS_V);
        let area_bits = read_unchecked(stats, stats_base + STATS_AREA);
        let cut = read_unchecked(stats, stats_base + STATS_CUT);

        let vector_x = read_unchecked(vectors, source);
        let vector_y = read_unchecked(vectors, source + 1);
        write_unchecked(out_vectors, out_vector, vector_x);
        write_unchecked(out_vectors, out_vector + 1, vector_y);

        let v = f32::from_bits(v_bits);
        let area = f32::from_bits(area_bits);
        let confidence = block_confidence(cost, v, area, cut, params.recalc_k);
        write_unchecked(out_confidence, out_block, confidence);
    } else {
        write_unchecked(out_vectors, out_vector, 0);
        write_unchecked(out_vectors, out_vector + 1, 0);
        write_unchecked(out_confidence, out_block, 0.0);
    }
}

/// Copies one centre's lags into a sub-pixel motion field per neighbour.
///
/// Each neighbour's table entry uses the same [GATHER_WORDS]-word layout as [pass_gather_lags].
/// When the lag is live (`table[entry + 3] != 0`), each block writes `[vx as f32 + ox, vy as f32 + oy]`
/// to `out_subpixel`; otherwise it writes `[0.0, 0.0]`.
///
/// One unit runs per block and the launch has one workgroup row per neighbour.
#[spirv(compute(threads(64)))]
pub fn pass_gather_subpixel(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(spec_constant(id = 0))] blocks: u32,
    #[spirv(spec_constant(id = 1))] vector_stride: u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] vectors: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] offsets: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] table: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out_subpixel: &mut [f32],
) {
    let block = global_id.x;
    let neighbour = global_id.y;
    if block >= blocks {
        return;
    }

    let entry = neighbour * GATHER_WORDS;
    let live = read_unchecked(table, entry + 3);
    let out_vector = neighbour * vector_stride + block * 2;

    if live != 0 {
        let vector_base = read_unchecked(table, entry);
        let source = vector_base + block * 2;
        let vector_x = read_unchecked(vectors, source);
        let vector_y = read_unchecked(vectors, source + 1);
        let offset_x = read_unchecked(offsets, source);
        let offset_y = read_unchecked(offsets, source + 1);
        let sub_x = vector_x as f32 + offset_x;
        let sub_y = vector_y as f32 + offset_y;
        write_unchecked(out_subpixel, out_vector, sub_x);
        write_unchecked(out_subpixel, out_vector + 1, sub_y);
    } else {
        write_unchecked(out_subpixel, out_vector, 0.0);
        write_unchecked(out_subpixel, out_vector + 1, 0.0);
    }
}

/// How far one fine block's match cost sits inside the grain's spread, between -1 and 1.
///
/// The excess `e` is the cost above two blocks of grain, `2 * v * n`, and the margin `t` is
/// `recalc_k * v * sqrt(8 * n * area)`. The confidence is `(t² - e²) / (t² + e²)`, with `v` no
/// lower than [V_FLOOR]. It is 1 for a match at the grain level and 0 on a lag whose `cut` word is
/// set. A match with no excess and no margin reads 1.
#[inline(always)]
fn block_confidence(cost: f32, v: f32, area: f32, cut: u32, recalc_k: f32) -> f32 {
    let v = fmax(v, V_FLOOR);
    let grain = 2.0 * v;
    let raw_excess = ffma(-grain, FINE_PIXELS, cost);
    let excess = fmax(raw_excess, 0.0);
    let spread_square = SPREAD_PIXELS * area;
    let spread = fsqrt(spread_square);
    let scaled_v = recalc_k * v;
    let margin = scaled_v * spread;
    let margin_square = margin * margin;
    let excess_square = excess * excess;
    let total = margin_square + excess_square;
    let safe_total = fmax(total, f32::MIN_POSITIVE);
    let difference = margin_square - excess_square;
    let ratio = difference / safe_total;
    let confidence = if total > 0.0 { ratio } else { 1.0 };

    if cut != 0 { 0.0 } else { confidence }
}
