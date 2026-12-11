use crate::gpu::shader_index::{
    MC_MAP_LUMA_CONFIDENCE_YUV420,
    MC_MAP_LUMA_CONFIDENCE_YUV422,
    MC_MAP_LUMA_CONFIDENCE_YUV444,
    MC_MAP_LUMA_FIELDS_YUV420,
    MC_MAP_LUMA_FIELDS_YUV422,
    MC_MAP_LUMA_FIELDS_YUV444,
};
use crate::gpu::{GpuClient, GpuError};
use crate::motion::chroma_map::{FieldLayout, Subsampling};
use crate::motion::gpu::chroma_map::{
    GpuConfidencePlanes,
    chroma_entries,
    map_luma_confidence,
    map_luma_fields,
};
use crate::motion::tests::chroma_map::{
    FOUR_FOUR_FOUR,
    FOUR_TWO_TWO,
    FOUR_TWO_ZERO,
    SENTINEL,
    check_an_even_count_of_in_bounds_luma_vectors_takes_the_lower_median,
    check_four_four_four_confidence_is_the_identity,
    check_four_four_four_confidence_matches_host,
    check_four_four_four_mapping_is_the_identity,
    check_four_two_two_halves_x_only,
    check_four_two_zero_confidence_matches_host,
    check_four_two_zero_halves_both_axes,
    check_odd_vectors_round_half_away_from_zero,
    check_pair_fields_map_like_window_fields,
    check_ragged_edge_chroma_blocks_take_in_bounds_luma_vectors,
    check_ragged_edge_chroma_blocks_take_the_lowest_in_bounds_confidence,
    check_ragged_edge_confidence_matches_host,
    check_the_footprint_median_is_taken_per_component,
    check_the_lowest_footprint_confidence_is_chosen,
    confidence_stride,
    layout,
};
use crate::testing::test_gpu_client;

/// Every chroma layout production maps onto.
const PARITY_LAYOUTS: [Subsampling; 3] = [FOUR_FOUR_FOUR, FOUR_TWO_TWO, FOUR_TWO_ZERO];

/// The words past each parity field, so a wrong stride shows.
const FIELD_PADDING: u32 = 6;

/// The block size and step of one block grid, the same on both planes.
#[derive(Debug, Clone, Copy)]
struct ParityGrid {
    /// The block size in pixels.
    blksize: u32,
    /// Pixels between neighbouring blocks.
    step: u32,
}

/// The test grid, and the fine grid production maps on.
const PARITY_GRIDS: [ParityGrid; 2] = [
    ParityGrid { blksize: 16, step: 8 },
    ParityGrid { blksize: 8, step: 4 },
];

/// The field layouts of both planes of one parity case.
#[derive(Debug, Clone, Copy)]
struct PlaneLayouts {
    /// The luma block grid.
    luma: FieldLayout,
    /// The chroma block grid.
    chroma: FieldLayout,
}

/// The `grid` layout of a `width` by `height` plane, its field stride padded by [FIELD_PADDING].
fn padded_layout(width: u32, height: u32, grid: ParityGrid) -> FieldLayout {
    let blocks_x = width.div_ceil(grid.step);
    let blocks_y = height.div_ceil(grid.step);

    FieldLayout {
        blocks_x,
        blocks_y,
        step: grid.step,
        blksize: grid.blksize,
        stride: blocks_x * blocks_y * 2 + FIELD_PADDING,
    }
}

/// The luma and chroma layouts of a `width` by `height` frame on `grid`.
fn parity_layouts(width: u32, height: u32, subsampling: Subsampling, grid: ParityGrid) -> PlaneLayouts {
    let chroma_width = width.div_ceil(1 << subsampling.shift_x);
    let chroma_height = height.div_ceil(1 << subsampling.shift_y);

    PlaneLayouts {
        luma: padded_layout(width, height, grid),
        chroma: padded_layout(chroma_width, chroma_height, grid),
    }
}

fn rust_gpu_fields(
    client: &GpuClient,
    luma_values: &[i32],
    initial: &[i32],
    luma: FieldLayout,
    chroma: FieldLayout,
    subsampling: Subsampling,
    fields: u32,
) -> Result<Vec<i32>, GpuError> {
    let luma_field = client.upload_read_only(luma_values)?;
    let chroma_field = client.upload(initial)?;

    map_luma_fields(
        client,
        &luma_field,
        luma,
        &chroma_field,
        chroma,
        subsampling,
        fields,
    )?;

    client.read(&chroma_field)
}

fn rust_gpu_confidence(
    client: &GpuClient,
    luma_values: &[f32],
    initial: &[f32],
    luma: FieldLayout,
    chroma: FieldLayout,
    subsampling: Subsampling,
    fields: u32,
) -> Result<Vec<f32>, GpuError> {
    let luma_planes = client.upload_read_only(luma_values)?;
    let chroma_planes = client.upload(initial)?;

    let luma_side = GpuConfidencePlanes {
        planes: &luma_planes,
        layout: luma,
        stride: confidence_stride(&luma),
    };
    let chroma_side = GpuConfidencePlanes {
        planes: &chroma_planes,
        layout: chroma,
        stride: confidence_stride(&chroma),
    };
    map_luma_confidence(client, luma_side, chroma_side, subsampling, fields)?;

    client.read(&chroma_planes)
}

#[test]
fn parity_covers_every_chroma_entry() {
    let mut covered = Vec::new();

    for subsampling in PARITY_LAYOUTS {
        for grid in PARITY_GRIDS {
            let PlaneLayouts { luma, chroma } = parity_layouts(1920, 1080, subsampling, grid);
            let entries = chroma_entries(luma, chroma, subsampling);
            let entries = entries.expect("every parity layout has sized entries");

            covered.push(entries.fields.name);
            covered.push(entries.confidence.name);
        }
    }

    let mut every = vec![
        MC_MAP_LUMA_FIELDS_YUV444.name,
        MC_MAP_LUMA_FIELDS_YUV422.name,
        MC_MAP_LUMA_FIELDS_YUV420.name,
        MC_MAP_LUMA_CONFIDENCE_YUV444.name,
        MC_MAP_LUMA_CONFIDENCE_YUV422.name,
        MC_MAP_LUMA_CONFIDENCE_YUV420.name,
    ];
    covered.sort_unstable();
    covered.dedup();
    every.sort_unstable();
    assert_eq!(covered, every);
}

#[test]
fn a_layout_without_a_sized_entry_is_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let luma = layout(64, 64);
    let narrow = layout(32, 32);
    let chroma = FieldLayout {
        blksize: narrow.blksize / 2,
        ..narrow
    };
    let luma_values = vec![0_i32; luma.stride as usize];
    let initial = vec![0_i32; chroma.stride as usize];

    let mapped = rust_gpu_fields(&gpu, &luma_values, &initial, luma, chroma, FOUR_TWO_ZERO, 1);

    assert!(
        matches!(mapped, Err(GpuError::MissingVariant { .. })),
        "a chroma block covering one luma block at 4:2:0 gave {mapped:?}"
    );
}

/// Maps `fields` luma fields onto the chroma grid on rust-gpu, the chroma words starting at zero.
fn map_fields_on_rust_gpu(
    luma_values: &[i32],
    luma: FieldLayout,
    chroma: FieldLayout,
    subsampling: Subsampling,
    fields: u32,
) -> Vec<i32> {
    let client = test_gpu_client();
    let chroma_len = (fields * chroma.stride) as usize;
    let zeroes = vec![0_i32; chroma_len];

    let mapped = rust_gpu_fields(&client, luma_values, &zeroes, luma, chroma, subsampling, fields);
    mapped.expect("the rust-gpu field map runs")
}

/// Maps `fields` luma confidence planes onto the chroma grid on rust-gpu, the chroma words
/// starting at [SENTINEL].
fn map_confidence_on_rust_gpu(
    luma_values: &[f32],
    luma: FieldLayout,
    chroma: FieldLayout,
    subsampling: Subsampling,
    fields: u32,
) -> Vec<f32> {
    let client = test_gpu_client();
    let chroma_len = (fields * confidence_stride(&chroma)) as usize;
    let sentinels = vec![SENTINEL; chroma_len];

    let mapped = rust_gpu_confidence(
        &client,
        luma_values,
        &sentinels,
        luma,
        chroma,
        subsampling,
        fields,
    );
    mapped.expect("the rust-gpu confidence map runs")
}

#[test]
fn four_four_four_mapping_is_the_identity_on_rust_gpu() {
    check_four_four_four_mapping_is_the_identity(map_fields_on_rust_gpu);
}

#[test]
fn four_two_zero_halves_both_axes_on_rust_gpu() {
    check_four_two_zero_halves_both_axes(map_fields_on_rust_gpu);
}

#[test]
fn four_two_two_halves_x_only_on_rust_gpu() {
    check_four_two_two_halves_x_only(map_fields_on_rust_gpu);
}

#[test]
fn the_footprint_median_is_taken_per_component_on_rust_gpu() {
    check_the_footprint_median_is_taken_per_component(map_fields_on_rust_gpu);
}

#[test]
fn odd_vectors_round_half_away_from_zero_on_rust_gpu() {
    check_odd_vectors_round_half_away_from_zero(map_fields_on_rust_gpu);
}

#[test]
fn pair_fields_map_like_window_fields_on_rust_gpu() {
    check_pair_fields_map_like_window_fields(map_fields_on_rust_gpu);
}

#[test]
fn ragged_edge_chroma_blocks_take_in_bounds_luma_vectors_on_rust_gpu() {
    check_ragged_edge_chroma_blocks_take_in_bounds_luma_vectors(map_fields_on_rust_gpu);
}

#[test]
fn an_even_count_of_in_bounds_luma_vectors_takes_the_lower_median_on_rust_gpu() {
    check_an_even_count_of_in_bounds_luma_vectors_takes_the_lower_median(map_fields_on_rust_gpu);
}

#[test]
fn four_two_zero_confidence_matches_host_on_rust_gpu() {
    check_four_two_zero_confidence_matches_host(map_confidence_on_rust_gpu);
}

#[test]
fn four_four_four_confidence_matches_host_on_rust_gpu() {
    check_four_four_four_confidence_matches_host(map_confidence_on_rust_gpu);
}

#[test]
fn four_four_four_confidence_is_the_identity_on_rust_gpu() {
    check_four_four_four_confidence_is_the_identity(map_confidence_on_rust_gpu);
}

#[test]
fn ragged_edge_confidence_matches_host_on_rust_gpu() {
    check_ragged_edge_confidence_matches_host(map_confidence_on_rust_gpu);
}

#[test]
fn ragged_edge_chroma_blocks_take_the_lowest_in_bounds_confidence_on_rust_gpu() {
    check_ragged_edge_chroma_blocks_take_the_lowest_in_bounds_confidence(map_confidence_on_rust_gpu);
}

#[test]
fn the_lowest_footprint_confidence_is_chosen_on_rust_gpu() {
    check_the_lowest_footprint_confidence_is_chosen(map_confidence_on_rust_gpu);
}
