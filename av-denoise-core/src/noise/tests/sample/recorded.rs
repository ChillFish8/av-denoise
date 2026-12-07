use super::{Plane, moved_blocks, moving_block, read_back, state_for};
use crate::noise::NOISE_CHANNELS;
use crate::noise::reading::READING_WORDS;
use crate::noise::state::ReadingSettings;
use crate::noise::temporal::RHO_SIGMA_GATE;
use crate::noise::tests::records::{BlockSpec, hashed_partials};
use crate::tune::tests::runtime::test_client;

/// A luma frame with moved texture, outliers, quiet blocks and moving blocks.
fn recorded_luma_blocks() -> Vec<BlockSpec> {
    let plane = Plane::luma(256, 192);
    let mut blocks = moved_blocks(plane, 101);

    for index in [7, 33, 120] {
        blocks[index].sigma = [40.0 / 255.0; NOISE_CHANNELS as usize];
    }

    for index in [2, 58] {
        blocks[index].sigma = [0.5 * RHO_SIGMA_GATE; NOISE_CHANNELS as usize];
    }

    for index in [11, 90, 150, 151] {
        blocks[index] = moving_block(3.0 / 255.0);
    }

    blocks
}

/// The reading words of [recorded_luma_blocks], recorded before each channel had its own checks.
///
/// The fourth word is channel 1's sample flag, which came after the recording and reads 0. So do
/// the band and flat cut words at the end, which the reading never writes.
const RECORDED_LUMA_WORDS: [u32; READING_WORDS as usize] = [
    0x3adaa02c, 0x00000000, 0x3f800000, 0x00000000, 0x3c3c3903, 0x00000000, 0x3c1cd525, 0x00000000,
    0x3e8cd626, 0x3f73ffff, 0x43370000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000,
];

#[test]
fn a_single_channel_reading_matches_the_channel_0_rules_word_for_word() {
    let client = test_client();
    let plane = Plane::luma(256, 192);
    let partials = hashed_partials(plane.width, plane.height, 101);
    let blocks = recorded_luma_blocks();
    let records = plane.records(&blocks);
    let settings = ReadingSettings::default();
    let state = state_for(&client, plane, true, settings, &partials, &records);
    state.queue_reading(0).expect("the reading queues");

    let (gpu, _) = read_back(&state, 0);
    let words = gpu.to_words();
    let bits: Vec<u32> = words.iter().map(|word| word.to_bits()).collect();

    assert_eq!(bits, RECORDED_LUMA_WORDS);
}
