use crate::helpers::{plane_shuffle_xor, read_unchecked, sync_cube, sync_plane, unroll, write_unchecked};

/// The floats one 8-lane group's transpose region takes, padded one past 64.
pub const TRANSPOSE_REGION: u32 = 65;

/// The floats one 8-lane group's stride-9 ping-pong transpose region takes.
pub const TRANSPOSE_STRIDE9_PINGPONG: u32 = 144;

/// The floats in one half of a stride-9 ping-pong transpose region.
const TRANSPOSE_STRIDE9_HALF: u32 = 72;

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

/// Transposes an 8x8 block held one column per lane into one row per lane using subgroup shuffles.
///
/// Every lane of the 8-lane group must call this.
#[inline(always)]
pub fn transpose8_shuffle(values: &mut [f32; 8], sub: u32) {
    let odd_lane = (sub & 1) != 0;
    unroll!(K in 0..4 => {
        let lo = (2 * K) as usize;
        let hi = (2 * K + 1) as usize;
        let sent = if odd_lane { values[lo] } else { values[hi] };
        let received = plane_shuffle_xor(sent, 1);
        if odd_lane {
            values[lo] = received;
        } else {
            values[hi] = received;
        }
    });

    let upper_pair = ((sub >> 1) & 1) != 0;
    unroll!(K in 0..2 => {
        unroll!(J in 0..2 => {
            let lo = (4 * K + J) as usize;
            let hi = (4 * K + 2 + J) as usize;
            let sent = if upper_pair { values[lo] } else { values[hi] };
            let received = plane_shuffle_xor(sent, 2);
            if upper_pair {
                values[lo] = received;
            } else {
                values[hi] = received;
            }
        });
    });

    let upper_quad = ((sub >> 2) & 1) != 0;
    unroll!(J in 0..4 => {
        let lo = J as usize;
        let hi = (4 + J) as usize;
        let sent = if upper_quad { values[lo] } else { values[hi] };
        let received = plane_shuffle_xor(sent, 4);
        if upper_quad {
            values[lo] = received;
        } else {
            values[hi] = received;
        }
    });
}

/// Transposes an 8x8 block through a stride-9 ping-pong shared buffer with one subgroup barrier.
///
/// `bank` alternates between 0 and 1 across consecutive calls so each transpose writes to the
/// inactive half before synchronising the subgroup.
#[inline(always)]
pub fn transpose8_stride9_lds<const N: usize>(
    buf: &mut [f32; N],
    values: &mut [f32; 8],
    sub: u32,
    slot: u32,
    bank: u32,
) {
    let region_start = slot * TRANSPOSE_STRIDE9_PINGPONG + bank * TRANSPOSE_STRIDE9_HALF;

    unroll!(I in 0..8 => {
        write_unchecked(buf, region_start + I * 9 + sub, values[I as usize]);
    });

    sync_plane();

    unroll!(I in 0..8 => {
        values[I as usize] = read_unchecked(buf, region_start + sub * 9 + I);
    });
}
