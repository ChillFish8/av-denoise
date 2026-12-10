use cubecl::prelude::*;

use crate::collab::kernels::fused::grain_distance::{grain_corrected_distance, grain_share_unit};
use crate::collab::tests::helpers::make_client;
use crate::nl4d::collab_pass::grain_matching;
use crate::nlmeans::ChannelMode;
use crate::noise::{GRAIN_AUTOCOV_WORDS, ReadingHistory};
use crate::tune::VariantSite;
use crate::tune::gpu::read_i32;
use crate::tune::tests::fixtures::{CollabSpec, collab_site, hashed_unit, split_sites, upload};
use crate::tune::tests::runtime::test_client;

const DISTANCE: f32 = 1.0;
const SCALE: f32 = 3.0;

/// Runs [grain_corrected_distance] once per `(dx, dy)` lag against `autocov`.
#[cube(launch_unchecked)]
fn corrected_distances(
    lags: &[i32],
    autocov: &[f32],
    output: &mut [f32],
    distance: f32,
    scale: f32,
    #[comptime] count: u32,
) {
    let index = ABSOLUTE_POS_X;
    let unit = grain_share_unit(scale);
    let zero_share = unit * autocov[0];

    if index < count {
        let dx = lags[(index * 2) as usize];
        let dy = lags[(index * 2 + 1) as usize];
        output[index as usize] = grain_corrected_distance(distance, dx, dy, autocov, unit, zero_share);
    }
}

fn run_corrected(table: &[f32], lags: &[(i32, i32)]) -> Vec<f32> {
    let client = make_client();
    let count = lags.len();
    let flat_lags: Vec<i32> = lags.iter().flat_map(|&(dx, dy)| [dx, dy]).collect();
    let lag_bytes = i32::as_bytes(&flat_lags);
    let lag_buf = client.create_from_slice(lag_bytes);
    let table_bytes = f32::as_bytes(table);
    let table_buf = client.create_from_slice(table_bytes);
    let output_bytes = count * size_of::<f32>();
    let output = client.empty(output_bytes);

    unsafe {
        corrected_distances::launch_unchecked(
            &client,
            CubeCount::new_1d(1),
            CubeDim::new_1d(64),
            BufferArg::from_raw_parts(lag_buf, flat_lags.len()),
            BufferArg::from_raw_parts(table_buf, table.len()),
            BufferArg::from_raw_parts(output.clone(), count),
            DISTANCE,
            SCALE,
            count as u32,
        );
    }

    let bytes = client
        .read_one(output)
        .expect("the corrected distances read back");
    f32::from_bytes(&bytes).to_vec()
}

/// `R(0, 0)` at `1e-3`, `R(1, 0)` at `4e-4` and every other lag at 0.
fn pinned_table() -> Vec<f32> {
    let mut table = vec![0.0f32; GRAIN_AUTOCOV_WORDS as usize];
    table[0] = 1.0e-3;
    table[1] = 4.0e-4;

    table
}

fn assert_close(actual: f32, expected: f32, label: &str) {
    let error = (actual - expected).abs();
    assert!(error <= 1.0e-6, "{label} is {actual}, expected {expected}");
}

#[test]
fn correction_subtracts_scaled_grain_share() {
    let table = pinned_table();
    let corrected = run_corrected(&table, &[(1, 0)]);

    assert_close(corrected[0], 0.7696, "(1, 0)");
}

#[test]
fn negative_lags_read_their_absolute_value() {
    let table = pinned_table();
    let corrected = run_corrected(&table, &[(1, 0), (-1, 0)]);

    assert_eq!(corrected[1], corrected[0]);
}

#[test]
fn lags_past_seven_read_zero_covariance() {
    let table = pinned_table();
    let corrected = run_corrected(&table, &[(8, 0), (0, -9)]);

    assert_close(corrected[0], 0.616, "(8, 0)");
    assert_close(corrected[1], 0.616, "(0, -9)");
}

#[test]
fn zero_table_leaves_distance() {
    let table = vec![0.0f32; GRAIN_AUTOCOV_WORDS as usize];
    let corrected = run_corrected(&table, &[(1, 0)]);

    assert_eq!(corrected[0], DISTANCE);
}

/// The column steps of [adjacent_match_frame], repeated every five columns.
const COLUMN_STEPS: [f32; 5] = [1.0, 1.0, 1.0, -1.0, -2.0];

/// How far each column step moves a pixel.
const STEP_SIZE: f32 = 0.01;

const FRAME_SIDE: u32 = 32;

/// A luma frame where each row holds its own hashed level plus a shared column pattern.
///
/// The reference at the top-left corner matches its copy 1 px right best, and its copy 4 px right
/// scores only slightly worse. A copy shifted down crosses rows with different levels and scores
/// far worse.
fn adjacent_match_frame() -> Vec<f32> {
    let mut column_offsets = Vec::with_capacity(FRAME_SIDE as usize);
    let mut offset = 0.0f32;
    for x in 0..FRAME_SIDE as usize {
        column_offsets.push(offset);
        offset += COLUMN_STEPS[x % COLUMN_STEPS.len()] * STEP_SIZE;
    }

    let mut frame = Vec::with_capacity((FRAME_SIDE * FRAME_SIDE) as usize);
    for y in 0..FRAME_SIDE {
        let row_level = hashed_unit(y, 11);
        let row = column_offsets.iter().map(|column| row_level + column);
        frame.extend(row);
    }

    frame
}

/// The position of the first reference's second member, with `table` bound when it is `Some`.
///
/// Every neighbour is gated, so the group is the centre frame's best positions in order.
fn second_member(table: Option<Vec<f32>>) -> (u32, u32) {
    let client = test_client();
    let mut spec = CollabSpec::new(FRAME_SIDE, FRAME_SIDE, ChannelMode::Luma, 1);
    spec.spatial_radius = 4;

    let mut site = collab_site(&client, &spec);
    let frame = adjacent_match_frame();
    let ring_frames = frame.repeat(3);
    let ring = upload(&client, &ring_frames);
    site.inputs.ring = ring.clone();
    site.inputs.ring_len = ring_frames.len();
    site.inputs.search_ring = ring;
    // Above every confidence the fixture plants.
    site.values.c_min = 2.0;

    if let Some(table) = table {
        site.inputs.grain_autocov = upload(&client, &table);
        site.shape.grain_matching = true;
    }

    let (search, _) = split_sites(&site);
    let members = search.real_outputs();
    search.launch(search.baseline(), &members);

    let words = read_i32(&client, &members.members, members.words()).expect("members read back");
    let packed = words[1] as u32;
    let x = packed & 0x1FFF;
    let y = (packed >> 13) & 0x1FFF;

    (x, y)
}

#[test]
fn grain_matching_drops_adjacent_grain_match() {
    let plain = second_member(None);
    assert_eq!(plain, (1, 0), "without the table the 1 px copy is a member");

    // A 1 px shift keeps most of the grain, so its share is far smaller than a 4 px shift's.
    let mut table = vec![0.0f32; GRAIN_AUTOCOV_WORDS as usize];
    table[0] = 1.0e-4;
    table[1] = 6.0e-5;

    let corrected = second_member(Some(table));
    assert_eq!(corrected, (4, 0), "with the table the 4 px copy wins");
}

#[test]
fn grain_matching_is_luma_with_a_reading_only() {
    let client = test_client();
    let history = ReadingHistory::new(&client, 2);
    let luma = ChannelMode::Luma.count();
    let chroma = ChannelMode::Chroma.count();

    assert!(grain_matching(luma, Some(&history)));
    assert!(!grain_matching(luma, None));
    assert!(!grain_matching(chroma, Some(&history)));
    assert!(!grain_matching(chroma, None));
}
