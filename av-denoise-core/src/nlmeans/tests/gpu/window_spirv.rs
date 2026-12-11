use std::collections::HashMap;

use crate::gpu::spirv_words;
use crate::nlmeans::gpu::buckets::{WindowBucket, window_shared_words};
use crate::nlmeans::gpu::window::{WindowKind, window_entry};
use crate::tune::SiteCandidate;
use crate::tune::sites::WindowCandidate;

/// The SPIR-V opcode of a scalar constant.
const OP_CONSTANT: u32 = 43;

/// The SPIR-V opcode of an array type.
const OP_TYPE_ARRAY: u32 = 28;

/// The SPIR-V opcode of a pointer type.
const OP_TYPE_POINTER: u32 = 32;

/// The SPIR-V opcode of a variable.
const OP_VARIABLE: u32 = 59;

/// The SPIR-V storage class of workgroup memory.
const STORAGE_WORKGROUP: u32 = 4;

/// The words of every workgroup array a SPIR-V module declares, each of 4-byte elements.
fn workgroup_words(module: &[u32]) -> u32 {
    let mut constants = HashMap::new();
    let mut array_lengths = HashMap::new();
    let mut workgroup_pointees = HashMap::new();
    let mut words = 0;
    let mut position = 5;

    while position < module.len() {
        let instruction = &module[position..];
        let count = (instruction[0] >> 16) as usize;
        let opcode = instruction[0] & 0xffff;

        match opcode {
            OP_CONSTANT => {
                constants.insert(instruction[2], instruction[3]);
            },
            OP_TYPE_ARRAY => {
                array_lengths.insert(instruction[1], instruction[3]);
            },
            OP_TYPE_POINTER if instruction[2] == STORAGE_WORKGROUP => {
                workgroup_pointees.insert(instruction[1], instruction[3]);
            },
            OP_VARIABLE if instruction[3] == STORAGE_WORKGROUP => {
                let array = workgroup_pointees[&instruction[1]];
                let length = array_lengths[&array];
                words += constants[&length];
            },
            _ => {},
        }

        position += count;
    }

    words
}

/// A direct entry never reads its one-word row sum array, so the compiler drops it from the module.
#[test]
fn window_shared_words_match_the_shader() {
    let kinds = [
        (WindowKind::Single, false),
        (WindowKind::SingleRef, false),
        (WindowKind::Pair, true),
        (WindowKind::PairRef, true),
    ];

    for (kind, pair) in kinds {
        let row_sum_arrays = if pair { 2 } else { 1 };
        for channels in [1, 2] {
            for &candidate in WindowCandidate::ALL {
                for &bucket in WindowBucket::ALL {
                    let entry = window_entry(kind, channels, candidate, bucket);
                    let module = spirv_words(entry).expect("the module unpacks");
                    let declared = workgroup_words(&module);
                    let dropped = row_sum_arrays * u32::from(!candidate.separable());

                    let words = window_shared_words(bucket, candidate, channels, pair);
                    assert_eq!(declared + dropped, words, "{}", entry.name);
                }
            }
        }
    }
}
