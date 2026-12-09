use crate::helpers::{read_unchecked, sync_cube, unroll, write_unchecked};

/// The floats one 8-lane group's transpose region takes, padded one past 64.
pub const TRANSPOSE_REGION: u32 = 65;

/// Transposes an 8x8 block held one column per lane into one row per lane, through `buf`.
///
/// `values` holds the lane's 8 values on entry and its transposed 8 on return. `slot` picks the
/// group's own [TRANSPOSE_REGION] floats of `buf`, padded so eight lanes writing consecutive rows
/// never collide on a bank. It runs two `sync_cube` barriers, so every thread of the workgroup must
/// call it.
#[inline(always)]
pub fn transpose8<const N: usize>(buf: &mut [f32; N], values: &mut [f32; 8], sub: u32, slot: u32) {
    let region_start = slot * TRANSPOSE_REGION;

    unroll!(I in 0..8 => {
        write_unchecked(buf, region_start + I * 8 + sub, values[I as usize]);
    });

    sync_cube();

    unroll!(I in 0..8 => {
        values[I as usize] = read_unchecked(buf, region_start + sub * 8 + I);
    });

    sync_cube();
}
