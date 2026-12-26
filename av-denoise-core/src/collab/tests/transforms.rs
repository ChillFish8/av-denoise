use crate::collab::constants::{TRANSPOSE_STRIDE9_PINGPONG_FLOATS, dct8_basis};

#[test]
fn dct8_basis_rows_are_orthonormal() {
    for first in 0..8u32 {
        for second in 0..8u32 {
            let mut dot = 0.0f64;
            for col in 0..8u32 {
                let first_entry = dct8_basis(first, col);
                let second_entry = dct8_basis(second, col);
                dot += first_entry * second_entry;
            }

            let expected = if first == second { 1.0 } else { 0.0 };
            assert!(
                (dot - expected).abs() < 1e-12,
                "rows {first} and {second}: dot {dot}"
            );
        }
    }
}

#[test]
fn xor_shuffle_butterfly_transposes_an_8x8_block() {
    let mut lanes = [[0.0f32; 8]; 8];
    for (col, lane) in lanes.iter_mut().enumerate() {
        for (row, slot) in lane.iter_mut().enumerate() {
            *slot = (row * 8 + col) as f32;
        }
    }

    let mut stage1 = lanes;
    for (sub, dst) in stage1.iter_mut().enumerate() {
        let odd_lane = (sub & 1) != 0;
        let partner = sub ^ 1;
        for k in 0..4 {
            let lo = 2 * k;
            let hi = 2 * k + 1;
            let received = if odd_lane {
                lanes[partner][hi]
            } else {
                lanes[partner][lo]
            };

            if odd_lane {
                dst[lo] = received;
            } else {
                dst[hi] = received;
            }
        }
    }

    let mut stage2 = stage1;
    for (sub, dst) in stage2.iter_mut().enumerate() {
        let upper_pair = ((sub >> 1) & 1) != 0;
        let partner = sub ^ 2;
        for k in 0..2 {
            for j in 0..2 {
                let lo = 4 * k + j;
                let hi = 4 * k + 2 + j;
                let received = if upper_pair {
                    stage1[partner][hi]
                } else {
                    stage1[partner][lo]
                };

                if upper_pair {
                    dst[lo] = received;
                } else {
                    dst[hi] = received;
                }
            }
        }
    }

    let mut stage3 = stage2;
    for (sub, dst) in stage3.iter_mut().enumerate() {
        let upper_quad = ((sub >> 2) & 1) != 0;
        let partner = sub ^ 4;
        for j in 0..4 {
            let lo = j;
            let hi = 4 + j;
            let received = if upper_quad {
                stage2[partner][hi]
            } else {
                stage2[partner][lo]
            };

            if upper_quad {
                dst[lo] = received;
            } else {
                dst[hi] = received;
            }
        }
    }

    for (row, lane) in stage3.iter().enumerate() {
        for (col, &got) in lane.iter().enumerate() {
            let expected = (row * 8 + col) as f32;
            assert_eq!(got, expected, "row {row} col {col}");
        }
    }
}

#[test]
fn stride9_pingpong_lds_transpose_is_bank_conflict_free() {
    let half = TRANSPOSE_STRIDE9_PINGPONG_FLOATS / 2;
    assert_eq!(half, 72);

    let mut buf = vec![0.0f32; TRANSPOSE_STRIDE9_PINGPONG_FLOATS as usize];
    for bank in 0..2u32 {
        let region_start = bank * half;

        for row in 0..8u32 {
            let mut banks = [false; 32];
            for sub in 0..8u32 {
                let index = region_start + row * 9 + sub;
                let bank_id = (index % 32) as usize;
                assert!(!banks[bank_id], "write bank conflict at row={row} sub={sub}");
                banks[bank_id] = true;
                buf[index as usize] = (row * 8 + sub) as f32;
            }
        }

        for col in 0..8u32 {
            let mut banks = [false; 32];
            for sub in 0..8u32 {
                let index = region_start + sub * 9 + col;
                let bank_id = (index % 32) as usize;
                assert!(!banks[bank_id], "read bank conflict at col={col} sub={sub}");
                banks[bank_id] = true;
                let expected = (sub * 8 + col) as f32;
                assert_eq!(buf[index as usize], expected);
            }
        }
    }
}
