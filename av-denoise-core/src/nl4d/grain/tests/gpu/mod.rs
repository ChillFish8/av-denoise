mod divisors;
mod kernels;
mod persistence;

/// Width and height of each grain parity case.
///
/// 41x23 leaves a partial cell on both edges and only one interior cell row.
const GRAIN_PARITY_SIZES: [(u32, u32); 3] = [(1920, 1080), (641, 359), (41, 23)];

/// The 4K frame the measure and project parity also run at.
const FOUR_K: (u32, u32) = (3840, 2160);

/// Every grain parity size and 4K.
fn sizes_with_four_k() -> Vec<(u32, u32)> {
    let mut sizes = GRAIN_PARITY_SIZES.to_vec();
    sizes.push(FOUR_K);

    sizes
}
