use cubecl::prelude::*;

/// Units in one cube of [pass_extrapolate_seeds].
pub const SEED_UNITS: u32 = 64;

/// Extrapolates the next lag's motion onto a level's grid.
///
/// One unit runs per block of the level. The fine field `2 * previous - before` is sampled
/// bilinearly at the block centre and rounded half up. Without `has_before` the field is
/// `2 * previous`. Positions past the outer fine block centres take the edge block's value.
#[cube(launch_unchecked)]
#[expect(
    clippy::too_many_arguments,
    reason = "the seeds bind both fine fields and the shape of both grids"
)]
pub fn pass_extrapolate_seeds(
    previous: &[i32],
    before: &[i32],
    out_seeds: &mut [i32],
    blocks_x: u32,
    blocks_y: u32,
    fine_blocks_x: u32,
    fine_blocks_y: u32,
    #[comptime] step: u32,
    #[comptime] fine_step: u32,
    #[comptime] has_before: bool,
) {
    let block = ABSOLUTE_POS_X;
    if block >= blocks_x * blocks_y {
        terminate!();
    }

    let block_x = block % blocks_x;
    let block_y = block / blocks_x;
    let inverse_step = comptime!(1.0f32 / fine_step as f32);
    let offset = comptime!(step / 2 - fine_step / 2);
    let last_x = (fine_blocks_x - 1) as f32;
    let last_y = (fine_blocks_y - 1) as f32;

    let centre_x = (block_x * step + offset) as f32;
    let centre_y = (block_y * step + offset) as f32;
    let position_x = f32::clamp(centre_x * inverse_step, 0.0f32, last_x);
    let position_y = f32::clamp(centre_y * inverse_step, 0.0f32, last_y);
    let low_x = f32::floor(position_x);
    let low_y = f32::floor(position_y);
    let blend_x = position_x - low_x;
    let blend_y = position_y - low_y;
    let left = low_x as u32;
    let top = low_y as u32;
    let right = u32::min(left + 1, fine_blocks_x - 1);
    let bottom = u32::min(top + 1, fine_blocks_y - 1);

    let top_left = (top * fine_blocks_x + left) * 2;
    let top_right = (top * fine_blocks_x + right) * 2;
    let bottom_left = (bottom * fine_blocks_x + left) * 2;
    let bottom_right = (bottom * fine_blocks_x + right) * 2;

    #[unroll]
    for axis in 0..2u32 {
        let upper_left = extrapolated(previous, before, top_left + axis, has_before);
        let upper_right = extrapolated(previous, before, top_right + axis, has_before);
        let lower_left = extrapolated(previous, before, bottom_left + axis, has_before);
        let lower_right = extrapolated(previous, before, bottom_right + axis, has_before);
        let upper = upper_left + (upper_right - upper_left) * blend_x;
        let lower = lower_left + (lower_right - lower_left) * blend_x;
        let value = upper + (lower - upper) * blend_y;
        let rounded = f32::floor(value + 0.5f32);

        out_seeds[(block * 2 + axis) as usize] = rounded as i32;
    }
}

/// One word of `2 * previous - before`, or of `2 * previous` without `has_before`.
#[cube]
fn extrapolated(previous: &[i32], before: &[i32], index: u32, #[comptime] has_before: bool) -> f32 {
    let recent = previous[index as usize];
    let mut older = 0i32;
    if has_before {
        older = before[index as usize];
    }

    (2i32 * recent - older) as f32
}
