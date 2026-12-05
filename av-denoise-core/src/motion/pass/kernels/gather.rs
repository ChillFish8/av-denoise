use cubecl::prelude::*;

use super::confidence::block_confidence;
use super::cut::STATS_CUT;
use super::stats::{STATS_AREA, STATS_V};

/// The words of one [pass_gather_lags] table entry.
pub const GATHER_WORDS: u32 = 4;

/// Copies one centre's lags into a field per neighbour, with each block's confidence.
///
/// Each neighbour's table entry holds the element offsets of its lag's vectors, costs and stats in
/// the pass ring, then 1 when the lag is live. A neighbour with no live lag gets zero vectors and
/// zero confidence.
///
/// One unit runs per block and the launch has one cube row per neighbour.
#[cube(launch_unchecked)]
pub fn pass_gather_lags(
    vectors: &[i32],
    costs: &[f32],
    stats: &[u32],
    table: &[u32],
    out_vectors: &mut [i32],
    out_confidence: &mut [f32],
    recalc_k: f32,
    #[comptime] blocks: u32,
    #[comptime] vector_stride: u32,
    #[comptime] confidence_stride: u32,
) {
    let block = ABSOLUTE_POS_X;
    let neighbour = ABSOLUTE_POS_Y;
    if block >= blocks {
        terminate!();
    }

    let entry = neighbour * GATHER_WORDS;
    let live = table[(entry + 3) as usize] != 0u32;
    let out_vector = (neighbour * vector_stride + block * 2u32) as usize;
    let out_block = (neighbour * confidence_stride + block) as usize;

    if live {
        let vector_base = table[entry as usize];
        let cost_base = table[(entry + 1) as usize];
        let stats_base = table[(entry + 2) as usize];
        let source = (vector_base + block * 2u32) as usize;
        let cost = costs[(cost_base + block) as usize];
        let v = f32::reinterpret(stats[(stats_base + STATS_V) as usize]);
        let area = f32::reinterpret(stats[(stats_base + STATS_AREA) as usize]);
        let cut = stats[(stats_base + STATS_CUT) as usize];

        out_vectors[out_vector] = vectors[source];
        out_vectors[out_vector + 1] = vectors[source + 1];
        out_confidence[out_block] = block_confidence(cost, v, area, cut, recalc_k);
    } else {
        out_vectors[out_vector] = 0i32;
        out_vectors[out_vector + 1] = 0i32;
        out_confidence[out_block] = 0.0f32;
    }
}
