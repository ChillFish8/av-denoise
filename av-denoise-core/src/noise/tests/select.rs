use crate::noise::select::{SELECT_DIGIT_BITS, SLOT_WRITTEN};

const SELECT_SHIFTS: [u32; 3] = [
    SELECT_DIGIT_BITS[1] + SELECT_DIGIT_BITS[2],
    SELECT_DIGIT_BITS[2],
    0,
];

/// A value between 0 and 1 from a hash of `seed` and `index`.
pub(crate) fn hashed_unit(seed: u32, index: u32) -> f32 {
    let mut hash = index.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2C1B_3C6D);
    hash ^= hash >> 12;
    hash = hash.wrapping_mul(0x297A_2D39);
    hash ^= hash >> 15;

    (hash >> 8) as f32 / (1u32 << 24) as f32
}

pub(crate) fn host_slot(keys: &[u32], rank: u32, digit: usize) -> [u32; 4] {
    let mut sorted = keys.to_vec();
    sorted.sort_unstable();

    let target = sorted[rank as usize];
    let shift = SELECT_SHIFTS[digit];
    let target_prefix = target >> shift;
    let below = sorted
        .iter()
        .filter(|&&key| (key >> shift) < target_prefix)
        .count() as u32;

    [
        target_prefix << shift,
        rank - below,
        keys.len() as u32,
        SLOT_WRITTEN,
    ]
}
