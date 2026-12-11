use crate::collab::kernels::group::{pack_pos_t_host, unpack_pos_host, unpack_t_host};

/// Positions spanning both halves of the packed word, including the largest value each 13-bit field
/// holds.
const POSITIONS: &[(u32, u32)] = &[
    (0, 0),
    (1, 0),
    (0, 1),
    (7, 12),
    (255, 256),
    (1919, 1079),
    (8191, 8191),
];

#[test]
fn pack_pos_t_round_trips_and_leaves_the_coordinates_readable() {
    for &(x, y, t) in &[
        (0u32, 0u32, 0u32),
        (1919, 1079, 0),
        (1912, 1072, 4),
        (7, 3, 1),
        // All three fields at their maximum at once, so none can bleed into another at saturation.
        (8191, 8191, 63),
    ] {
        let packed = pack_pos_t_host(x, y, t);
        let coords = unpack_pos_host(packed);
        let unpacked_t = unpack_t_host(packed);
        assert_eq!(coords, (x, y), "coords for ({x},{y},{t})");
        assert_eq!(unpacked_t, t, "t for ({x},{y},{t})");
    }
}

#[test]
fn a_position_packs_x_low_and_y_high() {
    let packed = pack_pos_t_host(7, 12, 0);
    assert_eq!(packed & 0x1FFF, 7, "x must sit in the low 13 bits");
    assert_eq!(packed >> 13, 12, "y must sit in the next 13 bits");
}

#[test]
fn distinct_positions_pack_to_distinct_words() {
    let mut seen = std::collections::HashSet::new();
    for &(x, y) in POSITIONS {
        let packed = pack_pos_t_host(x, y, 0);
        assert!(
            seen.insert(packed),
            "({x}, {y}) collided with an earlier position"
        );
    }
}
