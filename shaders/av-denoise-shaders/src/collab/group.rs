/// Packs a candidate position and the neighbour it came from into one word.
///
/// `x` takes bits 0..13, `y` bits 13..26 and `t` bits 26..32. `t` is 0 for a centre-frame
/// position and `neighbour_index + 1` otherwise.
#[inline(always)]
pub fn pack_pos_t(x: u32, y: u32, t: u32) -> u32 {
    (t << 26) | (y << 13) | x
}

/// The neighbour field [pack_pos_t] wrote.
#[inline(always)]
pub fn unpack_t(packed: u32) -> u32 {
    packed >> 26
}

/// Clamps a candidate top-left coordinate to `0..=max_pos`.
#[inline(always)]
pub fn clamp_top_left(value: i32, max_pos: u32) -> u32 {
    let limit = max_pos as i32;
    let raised = if value < 0 { 0 } else { value };
    let clamped = if raised > limit { limit } else { raised };

    clamped as u32
}
