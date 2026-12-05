use cubecl::prelude::*;

use super::cut::STATS_CUT;

/// Units in one cube of [pass_clear_lag].
pub const CLEAR_UNITS: u32 = 256;

/// Zeroes one lag's vectors, offsets, costs and stats words before `cut`.
///
/// One unit runs per fine block. The `cut` word, word 4, is left alone.
#[cube(launch_unchecked)]
pub fn pass_clear_lag(
    vectors: &mut [i32],
    offsets: &mut [f32],
    costs: &mut [f32],
    stats: &mut [f32],
    blocks: u32,
) {
    let block = ABSOLUTE_POS_X;
    if block < STATS_CUT {
        stats[block as usize] = 0.0f32;
    }

    if block >= blocks {
        terminate!();
    }

    vectors[(block * 2) as usize] = 0i32;
    vectors[(block * 2 + 1) as usize] = 0i32;
    offsets[(block * 2) as usize] = 0.0f32;
    offsets[(block * 2 + 1) as usize] = 0.0f32;
    costs[block as usize] = 0.0f32;
}
