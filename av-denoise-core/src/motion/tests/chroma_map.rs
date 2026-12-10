use cubecl::prelude::*;

use crate::motion::chroma_map::{
    ConfidencePlanes,
    FieldLayout,
    Subsampling,
    map_luma_confidence,
    map_luma_fields,
};
use crate::tune::gpu::{read_f32, read_i32};
use crate::tune::tests::runtime::test_client;

pub(crate) const STEP: u32 = 8;
pub(crate) const BLKSIZE: u32 = 16;

pub(crate) const FOUR_FOUR_FOUR: Subsampling = Subsampling {
    shift_x: 0,
    shift_y: 0,
};
pub(crate) const FOUR_TWO_TWO: Subsampling = Subsampling {
    shift_x: 1,
    shift_y: 0,
};
pub(crate) const FOUR_TWO_ZERO: Subsampling = Subsampling {
    shift_x: 1,
    shift_y: 1,
};

/// The value padding and unwritten blocks of a mapped confidence keep.
pub(crate) const SENTINEL: f32 = -7.0;

/// Maps `fields` luma fields onto the chroma grid, the chroma words starting at zero.
pub(crate) type FieldMapRunner = fn(&[i32], FieldLayout, FieldLayout, Subsampling, u32) -> Vec<i32>;

/// Maps `fields` luma confidence planes, [confidence_stride] apart, onto the chroma grid, the
/// chroma words starting at [SENTINEL].
pub(crate) type ConfidenceMapRunner = fn(&[f32], FieldLayout, FieldLayout, Subsampling, u32) -> Vec<f32>;

pub(crate) fn layout(width: u32, height: u32) -> FieldLayout {
    let blocks_x = width.div_ceil(STEP);
    let blocks_y = height.div_ceil(STEP);

    FieldLayout {
        blocks_x,
        blocks_y,
        step: STEP,
        blksize: BLKSIZE,
        stride: blocks_x * blocks_y * 2,
    }
}

fn block_count(layout: &FieldLayout) -> usize {
    (layout.blocks_x * layout.blocks_y) as usize
}

/// Gives every luma block of every field the vector `vector_of(field, block_col, block_row)`.
fn field_vectors(
    luma: &FieldLayout,
    fields: u32,
    vector_of: impl Fn(u32, u32, u32) -> (i32, i32),
) -> Vec<i32> {
    let mut values = Vec::new();
    for field in 0..fields {
        for row in 0..luma.blocks_y {
            for col in 0..luma.blocks_x {
                let (x, y) = vector_of(field, col, row);
                values.push(x);
                values.push(y);
            }
        }
    }

    values
}

fn map_fields_on_cubecl(
    luma_values: &[i32],
    luma: FieldLayout,
    chroma: FieldLayout,
    subsampling: Subsampling,
    fields: u32,
) -> Vec<i32> {
    let client = test_client();
    let luma_bytes = i32::as_bytes(luma_values);
    let luma_field = client.create_from_slice(luma_bytes);
    let chroma_len = (fields * chroma.stride) as usize;
    let zeroes = vec![0i32; chroma_len];
    let zero_bytes = i32::as_bytes(&zeroes);
    let chroma_field = client.create_from_slice(zero_bytes);

    map_luma_fields(
        &client,
        &luma_field,
        luma,
        &chroma_field,
        chroma,
        subsampling,
        fields,
    );

    read_i32(&client, &chroma_field, chroma_len).expect("the mapped field reads back")
}

fn vector_at(mapped: &[i32], chroma: &FieldLayout, field: u32, col: u32, row: u32) -> (i32, i32) {
    let block = (row * chroma.blocks_x + col) as usize;
    let index = field as usize * chroma.stride as usize + block * 2;

    (mapped[index], mapped[index + 1])
}

pub(crate) fn check_four_four_four_mapping_is_the_identity(map: FieldMapRunner) {
    let luma = layout(48, 40);
    let values = field_vectors(&luma, 1, |_, col, row| (col as i32 * 3 - 7, row as i32 * -5 + 2));

    let mapped = map(&values, luma, luma, FOUR_FOUR_FOUR, 1);

    assert_eq!(mapped, values);
}

pub(crate) fn check_four_two_zero_halves_both_axes(map: FieldMapRunner) {
    let luma = layout(64, 64);
    let chroma = layout(32, 32);
    let values = field_vectors(&luma, 1, |_, _, _| (12, -20));

    let mapped = map(&values, luma, chroma, FOUR_TWO_ZERO, 1);

    for block in 0..block_count(&chroma) {
        assert_eq!(&mapped[block * 2..block * 2 + 2], &[6, -10]);
    }
}

pub(crate) fn check_four_two_two_halves_x_only(map: FieldMapRunner) {
    let luma = layout(64, 64);
    let chroma = layout(32, 64);
    let values = field_vectors(&luma, 1, |_, _, row| (12, row as i32 * 10 - 30));

    let mapped = map(&values, luma, chroma, FOUR_TWO_TWO, 1);

    for row in 0..chroma.blocks_y {
        for col in 0..chroma.blocks_x {
            let expected = (6, row as i32 * 10 - 30);
            assert_eq!(
                vector_at(&mapped, &chroma, 0, col, row),
                expected,
                "block {col},{row}"
            );
        }
    }
}

pub(crate) fn check_the_footprint_median_is_taken_per_component(map: FieldMapRunner) {
    let luma = layout(64, 64);
    let chroma = layout(32, 32);
    let footprint_x = [[2, 4, 6], [8, 10, 12], [14, 16, 18]];
    let footprint_y = [[-40, 4, 8], [-8, 100, 0], [12, -4, 6]];
    let values = field_vectors(&luma, 1, |_, col, row| {
        if col < 3 && row < 3 {
            (
                footprint_x[row as usize][col as usize],
                footprint_y[row as usize][col as usize],
            )
        } else {
            (500, 500)
        }
    });

    let mapped = map(&values, luma, chroma, FOUR_TWO_ZERO, 1);

    // The lower median of x is 10 and of y is 4, and both are then halved.
    assert_eq!(vector_at(&mapped, &chroma, 0, 0, 0), (5, 2));
}

pub(crate) fn check_odd_vectors_round_half_away_from_zero(map: FieldMapRunner) {
    let luma = layout(64, 64);
    let chroma = layout(32, 32);
    let cases = [
        ((1, -1), (1, -1)),
        ((3, -3), (2, -2)),
        ((5, -7), (3, -4)),
        ((0, 2), (0, 1)),
    ];

    for (vector, expected) in cases {
        let values = field_vectors(&luma, 1, |_, _, _| vector);

        let mapped = map(&values, luma, chroma, FOUR_TWO_ZERO, 1);

        assert_eq!(
            vector_at(&mapped, &chroma, 0, 1, 1),
            expected,
            "vector {vector:?}"
        );
    }
}

pub(crate) fn check_pair_fields_map_like_window_fields(map: FieldMapRunner) {
    let luma = layout(64, 64);
    let chroma = layout(32, 32);
    let vector_of = |field: u32, col: u32, row: u32| {
        let x = (field * 14 + col * 2 + row * 6) as i32 - 20;
        let y = (field * 10 + col * 4) as i32 - row as i32 * 2;
        (x, y)
    };
    let values = field_vectors(&luma, 2, vector_of);

    let windowed = map(&values, luma, chroma, FOUR_TWO_ZERO, 2);

    // A pair pads each direction, so the same fields sit further apart than in a window.
    let padding = 8;
    let luma_pair = FieldLayout {
        stride: luma.stride + padding,
        ..luma
    };
    let chroma_pair = FieldLayout {
        stride: chroma.stride + padding,
        ..chroma
    };
    let mut padded = Vec::new();
    for field in 0..2 {
        let start = field * luma.stride as usize;
        padded.extend_from_slice(&values[start..start + luma.stride as usize]);
        let sentinels = std::iter::repeat_n(9999, padding as usize);
        padded.extend(sentinels);
    }

    let paired = map(&padded, luma_pair, chroma_pair, FOUR_TWO_ZERO, 2);

    for field in 0..2 {
        for row in 0..chroma.blocks_y {
            for col in 0..chroma.blocks_x {
                let expected = vector_at(&windowed, &chroma, field, col, row);
                let actual = vector_at(&paired, &chroma_pair, field, col, row);
                assert_eq!(actual, expected, "field {field} block {col},{row}");
            }
        }
    }
}

pub(crate) fn check_ragged_edge_chroma_blocks_take_in_bounds_luma_vectors(map: FieldMapRunner) {
    let luma = layout(37, 35);
    let chroma = layout(19, 18);
    assert_eq!((luma.blocks_x, luma.blocks_y), (5, 5));
    assert_eq!((chroma.blocks_x, chroma.blocks_y), (3, 3));
    let values = field_vectors(&luma, 1, |_, col, row| (col as i32 * 20, row as i32 * 40));

    let mapped = map(&values, luma, chroma, FOUR_TWO_ZERO, 1);

    // The last chroma block covers luma blocks 4..7, and only block 4 is inside the grid.
    assert_eq!(vector_at(&mapped, &chroma, 0, 2, 2), (40, 80));
    // The middle block covers luma blocks 2..5, and only blocks 2..=4 are inside, giving column 3.
    assert_eq!(vector_at(&mapped, &chroma, 0, 1, 1), (30, 60));
}

pub(crate) fn check_an_even_count_of_in_bounds_luma_vectors_takes_the_lower_median(map: FieldMapRunner) {
    let luma = layout(29, 16);
    let chroma = layout(15, 8);
    assert_eq!((luma.blocks_x, luma.blocks_y), (4, 2));
    assert_eq!((chroma.blocks_x, chroma.blocks_y), (2, 1));
    let values = field_vectors(&luma, 1, |_, col, row| (col as i32 * 20, row as i32 * 40));

    let mapped = map(&values, luma, chroma, FOUR_TWO_ZERO, 1);

    // The last chroma block covers luma columns 2..5 and rows 0..3, and columns 2..=3 and rows 0..=1 are
    // inside. Each axis has two live values, so the smaller one wins before halving.
    assert_eq!(vector_at(&mapped, &chroma, 0, 1, 0), (20, 0));
}

#[test]
fn four_four_four_mapping_is_the_identity() {
    check_four_four_four_mapping_is_the_identity(map_fields_on_cubecl);
}

#[test]
fn four_two_zero_halves_both_axes() {
    check_four_two_zero_halves_both_axes(map_fields_on_cubecl);
}

#[test]
fn four_two_two_halves_x_only() {
    check_four_two_two_halves_x_only(map_fields_on_cubecl);
}

#[test]
fn the_footprint_median_is_taken_per_component() {
    check_the_footprint_median_is_taken_per_component(map_fields_on_cubecl);
}

#[test]
fn odd_vectors_round_half_away_from_zero() {
    check_odd_vectors_round_half_away_from_zero(map_fields_on_cubecl);
}

#[test]
fn pair_fields_map_like_window_fields() {
    check_pair_fields_map_like_window_fields(map_fields_on_cubecl);
}

#[test]
fn ragged_edge_chroma_blocks_take_in_bounds_luma_vectors() {
    check_ragged_edge_chroma_blocks_take_in_bounds_luma_vectors(map_fields_on_cubecl);
}

#[test]
fn an_even_count_of_in_bounds_luma_vectors_takes_the_lower_median() {
    check_an_even_count_of_in_bounds_luma_vectors_takes_the_lower_median(map_fields_on_cubecl);
}

/// The `f32` values between two confidence planes, wider than the blocks so a wrong stride shows.
pub(crate) fn confidence_stride(layout: &FieldLayout) -> u32 {
    layout.blocks_x * layout.blocks_y + 5
}

/// A distinct confidence for every luma block of every field, with padding left at -1.
fn luma_confidence(luma: &FieldLayout, fields: u32) -> Vec<f32> {
    let stride = confidence_stride(luma) as usize;
    let blocks = block_count(luma);
    let mut values = vec![-1.0f32; fields as usize * stride];
    for field in 0..fields as usize {
        for block in 0..blocks {
            let hashed = ((field * blocks + block) as u32).wrapping_mul(2_654_435_761);
            values[field * stride + block] = hashed as f32 / u32::MAX as f32;
        }
    }

    values
}

/// The luma blocks a chroma block covers along one axis.
fn axis_covers(luma: &FieldLayout, chroma: &FieldLayout, shift: u32) -> u32 {
    let area = chroma.blksize << shift;

    area.saturating_sub(luma.blksize) / luma.step + 1
}

/// The luma blocks a chroma block reads along one axis, clamped into the grid as the kernel does.
fn axis_blocks(
    chroma_block: u32,
    luma: &FieldLayout,
    chroma: &FieldLayout,
    shift: u32,
    blocks: u32,
) -> Vec<u32> {
    let covers = axis_covers(luma, chroma, shift);
    let origin = (chroma_block * chroma.step) << shift;
    let start = origin / luma.step;
    let last = (start + covers - 1).min(blocks - 1);
    let first = start.min(last);

    (0..covers).map(|offset| (first + offset).min(last)).collect()
}

/// The lowest luma confidence under each chroma block, with padding left at the sentinel.
fn map_confidence_host(
    luma_values: &[f32],
    luma: &FieldLayout,
    chroma: &FieldLayout,
    subsampling: Subsampling,
    fields: u32,
) -> Vec<f32> {
    let luma_stride = confidence_stride(luma) as usize;
    let chroma_stride = confidence_stride(chroma) as usize;
    let mut mapped = vec![SENTINEL; fields as usize * chroma_stride];
    for field in 0..fields as usize {
        for row in 0..chroma.blocks_y {
            let rows = axis_blocks(row, luma, chroma, subsampling.shift_y, luma.blocks_y);
            for col in 0..chroma.blocks_x {
                let cols = axis_blocks(col, luma, chroma, subsampling.shift_x, luma.blocks_x);
                let mut lowest = 1.0f32;
                for &luma_row in &rows {
                    for &luma_col in &cols {
                        let block = (luma_row * luma.blocks_x + luma_col) as usize;
                        lowest = lowest.min(luma_values[field * luma_stride + block]);
                    }
                }

                let block = (row * chroma.blocks_x + col) as usize;
                mapped[field * chroma_stride + block] = lowest;
            }
        }
    }

    mapped
}

fn map_confidence_on_cubecl(
    luma_values: &[f32],
    luma: FieldLayout,
    chroma: FieldLayout,
    subsampling: Subsampling,
    fields: u32,
) -> Vec<f32> {
    let client = test_client();
    let luma_bytes = f32::as_bytes(luma_values);
    let luma_planes = client.create_from_slice(luma_bytes);
    let chroma_len = (fields * confidence_stride(&chroma)) as usize;
    let sentinels = vec![SENTINEL; chroma_len];
    let sentinel_bytes = f32::as_bytes(&sentinels);
    let chroma_planes = client.create_from_slice(sentinel_bytes);

    let luma_side = ConfidencePlanes {
        planes: &luma_planes,
        layout: luma,
        stride: confidence_stride(&luma),
    };
    let chroma_side = ConfidencePlanes {
        planes: &chroma_planes,
        layout: chroma,
        stride: confidence_stride(&chroma),
    };
    map_luma_confidence(&client, luma_side, chroma_side, subsampling, fields);

    read_f32(&client, &chroma_planes, chroma_len).expect("the mapped confidence reads back")
}

fn assert_confidence_matches_host(
    map: ConfidenceMapRunner,
    luma: FieldLayout,
    chroma: FieldLayout,
    subsampling: Subsampling,
) {
    let fields = 3;
    let values = luma_confidence(&luma, fields);

    let gpu = map(&values, luma, chroma, subsampling, fields);
    let host = map_confidence_host(&values, &luma, &chroma, subsampling, fields);

    assert_eq!(gpu, host);
}

pub(crate) fn check_four_two_zero_confidence_matches_host(map: ConfidenceMapRunner) {
    assert_confidence_matches_host(map, layout(64, 48), layout(32, 24), FOUR_TWO_ZERO);
}

pub(crate) fn check_four_four_four_confidence_matches_host(map: ConfidenceMapRunner) {
    let luma = layout(48, 40);

    assert_confidence_matches_host(map, luma, luma, FOUR_FOUR_FOUR);
}

pub(crate) fn check_four_four_four_confidence_is_the_identity(map: ConfidenceMapRunner) {
    let luma = layout(48, 40);
    let values = luma_confidence(&luma, 2);

    let mapped = map(&values, luma, luma, FOUR_FOUR_FOUR, 2);

    let blocks = block_count(&luma);
    let stride = confidence_stride(&luma) as usize;
    for field in 0..2 {
        let start = field * stride;
        assert_eq!(&mapped[start..start + blocks], &values[start..start + blocks]);
    }
}

pub(crate) fn check_ragged_edge_confidence_matches_host(map: ConfidenceMapRunner) {
    assert_confidence_matches_host(map, layout(37, 35), layout(19, 18), FOUR_TWO_ZERO);
}

pub(crate) fn check_ragged_edge_chroma_blocks_take_the_lowest_in_bounds_confidence(map: ConfidenceMapRunner) {
    let luma = layout(37, 35);
    let chroma = layout(19, 18);
    let mut values = vec![0.9f32; confidence_stride(&luma) as usize];
    let last_block = (luma.blocks_y * luma.blocks_x - 1) as usize;
    values[last_block] = 0.25;

    let mapped = map(&values, luma, chroma, FOUR_TWO_ZERO, 1);

    // The last chroma block covers luma blocks 4..7 on each axis, and only block (4, 4) is inside.
    let last_chroma = (chroma.blocks_y * chroma.blocks_x - 1) as usize;
    assert_eq!(mapped[last_chroma], 0.25);
    assert_eq!(mapped[0], 0.9);
}

pub(crate) fn check_the_lowest_footprint_confidence_is_chosen(map: ConfidenceMapRunner) {
    let luma = layout(64, 64);
    let chroma = layout(32, 32);
    let mut values = vec![0.8f32; confidence_stride(&luma) as usize];
    let inside = (2 * luma.blocks_x + 1) as usize;
    let outside = (3 * luma.blocks_x + 3) as usize;
    values[inside] = 0.1;
    values[outside] = 0.05;

    let mapped = map(&values, luma, chroma, FOUR_TWO_ZERO, 1);

    // Chroma block (0, 0) covers luma blocks 0..=2 on each axis, so it holds column 1 of row 2 but
    // not column 3 of row 3. Chroma block (1, 1) covers 2..=4 and holds both.
    assert_eq!(mapped[0], 0.1);
    let next = (chroma.blocks_x + 1) as usize;
    assert_eq!(mapped[next], 0.05);
}

#[test]
fn four_two_zero_confidence_matches_host() {
    check_four_two_zero_confidence_matches_host(map_confidence_on_cubecl);
}

#[test]
fn four_four_four_confidence_matches_host() {
    check_four_four_four_confidence_matches_host(map_confidence_on_cubecl);
}

#[test]
fn four_four_four_confidence_is_the_identity() {
    check_four_four_four_confidence_is_the_identity(map_confidence_on_cubecl);
}

#[test]
fn ragged_edge_confidence_matches_host() {
    check_ragged_edge_confidence_matches_host(map_confidence_on_cubecl);
}

#[test]
fn ragged_edge_chroma_blocks_take_the_lowest_in_bounds_confidence() {
    check_ragged_edge_chroma_blocks_take_the_lowest_in_bounds_confidence(map_confidence_on_cubecl);
}

#[test]
fn the_lowest_footprint_confidence_is_chosen() {
    check_the_lowest_footprint_confidence_is_chosen(map_confidence_on_cubecl);
}
