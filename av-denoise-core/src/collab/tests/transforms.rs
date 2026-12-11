use crate::collab::kernels::transforms::dct8_basis;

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
