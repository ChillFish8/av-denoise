use crate::nl4d::collab_pass::grain_matching;
use crate::nlmeans::ChannelMode;
use crate::noise::{GRAIN_AUTOCOV_WORDS, ReadingHistory};
use crate::tune::VariantSite;
use crate::tune::gpu::read_i32;
use crate::tune::tests::fixtures::{CollabSpec, collab_site, hashed_unit, split_sites, upload};
use crate::tune::tests::runtime::test_client;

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
