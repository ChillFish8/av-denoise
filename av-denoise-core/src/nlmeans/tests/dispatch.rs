use crate::motion::neighbour_idx_for_k;

#[test]
fn matches_the_sequential_fill_order() {
    for radius in 1..=8u32 {
        let mut expected = 0u32;
        for k in -(radius as i32)..=(radius as i32) {
            if k == 0 {
                continue;
            }

            let idx = neighbour_idx_for_k(radius, k);
            assert_eq!(idx, expected, "radius={radius} k={k}");
            expected += 1;
        }
    }
}

/// Distinct indices keep one frame's confidence off another frame's temporal weight.
#[test]
fn forward_and_backward_indices_are_distinct_and_in_range() {
    for radius in 1..=8u32 {
        for q_k in -(radius as i32)..0 {
            let forward = neighbour_idx_for_k(radius, q_k);
            let backward = neighbour_idx_for_k(radius, -q_k);
            assert_ne!(forward, backward, "radius={radius} q_k={q_k}");
            assert!(forward < 2 * radius, "radius={radius} q_k={q_k} fwd={forward}");
            assert!(backward < 2 * radius, "radius={radius} q_k={q_k} bwd={backward}");
        }
    }
}

#[test]
fn radius_two_explicit_indices() {
    let back_two = neighbour_idx_for_k(2, -2);
    let back_one = neighbour_idx_for_k(2, -1);
    let forward_one = neighbour_idx_for_k(2, 1);
    let forward_two = neighbour_idx_for_k(2, 2);
    assert_eq!(back_two, 0);
    assert_eq!(back_one, 1);
    assert_eq!(forward_one, 2);
    assert_eq!(forward_two, 3);
}
