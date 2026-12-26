#![cfg(feature = "vulkan")]

use std::collections::HashMap;

use crate::gpu::shader_index::GRAIN_MEASURE;
use crate::gpu::spirv_words;

/// The SPIR-V opcode of `OpDecorate`.
const OP_DECORATE: u32 = 71;

/// The SPIR-V decoration `SpecId`.
const DECORATION_SPEC_ID: u32 = 1;

/// The SPIR-V opcode of `OpSpecConstant`.
const OP_SPEC_CONSTANT: u32 = 50;

/// The SPIR-V opcode of `OpSpecConstantOp`.
const OP_SPEC_CONSTANT_OP: u32 = 52;

/// The SPIR-V opcode of `OpBitcast`.
const OP_BITCAST: u32 = 124;

/// The SPIR-V opcode of `OpFDiv`.
const OP_F_DIV: u32 = 136;

/// The spec id behind each `OpFDiv` divisor that is a spec constant, directly or through a
/// bitcast.
fn spec_divisors(words: &[u32]) -> Vec<u32> {
    let mut spec_ids = HashMap::new();
    let mut spec_constants = Vec::new();
    let mut bitcasts = HashMap::new();
    let mut divisors = Vec::new();

    let mut position = 5;
    while position < words.len() {
        let word_count = (words[position] >> 16) as usize;
        let opcode = words[position] & 0xffff;
        let operands = &words[position + 1..position + word_count];
        let is_spec_id = (opcode == OP_DECORATE) && (operands[1] == DECORATION_SPEC_ID);
        let is_spec_bitcast = (opcode == OP_SPEC_CONSTANT_OP) && (operands[2] == OP_BITCAST);

        if is_spec_id {
            spec_ids.insert(operands[0], operands[2]);
        } else if opcode == OP_SPEC_CONSTANT {
            spec_constants.push(operands[1]);
        } else if is_spec_bitcast {
            bitcasts.insert(operands[1], operands[3]);
        } else if opcode == OP_BITCAST {
            bitcasts.insert(operands[1], operands[2]);
        } else if opcode == OP_F_DIV {
            divisors.push(operands[3]);
        }

        position += word_count;
    }

    let mut found = Vec::new();
    for divisor in divisors {
        let source = bitcasts.get(&divisor).copied().unwrap_or(divisor);
        if spec_constants.contains(&source) {
            found.push(spec_ids[&source]);
        }
    }

    found
}

#[test]
fn grain_divisors_stay_spec_constants() {
    let words = spirv_words(&GRAIN_MEASURE).expect("decompress grain_measure");
    let std_divisor_id = GRAIN_MEASURE.spec_ids[8];
    let shift_w_id = GRAIN_MEASURE.spec_ids[9];
    let shift_h_id = GRAIN_MEASURE.spec_ids[10];

    let mut found = spec_divisors(&words);
    found.sort_unstable();

    assert_eq!(found, [std_divisor_id, shift_w_id, shift_h_id]);
}
