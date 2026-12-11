#![cfg(feature = "vulkan")]

use std::collections::{HashMap, HashSet};

use crate::collab::PATCH_SIZE;
use crate::gpu::shader_index::COLLAB_NORMALISE;
use crate::gpu::spirv_words;

/// The words of the SPIR-V module header.
const SPIRV_HEADER_WORDS: usize = 5;

/// The SPIR-V opcode of `OpExtInstImport`.
const OP_EXT_INST_IMPORT: u32 = 11;

/// The SPIR-V opcode of `OpExtInst`.
const OP_EXT_INST: u32 = 12;

/// The SPIR-V opcode of `OpConstant`.
const OP_CONSTANT: u32 = 43;

/// The SPIR-V opcode of `OpLoad`.
const OP_LOAD: u32 = 61;

/// The SPIR-V opcode of `OpAccessChain`.
const OP_ACCESS_CHAIN: u32 = 65;

/// The SPIR-V opcode of `OpInBoundsAccessChain`.
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;

/// The SPIR-V opcode of `OpDecorate`.
const OP_DECORATE: u32 = 71;

/// The SPIR-V opcode of `OpConvertSToF`.
const OP_CONVERT_S_TO_F: u32 = 111;

/// The SPIR-V opcode of `OpFMul`.
const OP_F_MUL: u32 = 133;

/// The SPIR-V opcode of `OpPhi`.
const OP_PHI: u32 = 245;

/// The SPIR-V decoration `Binding`.
const DECORATION_BINDING: u32 = 33;

/// The SPIR-V decoration `NoContraction`.
const DECORATION_NO_CONTRACTION: u32 = 42;

/// The `GLSL.std.450` instruction number of `Fma`.
const GLSL_FMA: u32 = 50;

/// The `collab_normalise` binding of the weight map.
const WSUM_BINDING: u32 = 1;

/// The `collab_normalise` binding of the window taps.
const KAISER_BINDING: u32 = 2;

/// The taps of the 8x8 weight window.
const WINDOW_TAPS: usize = 64;

/// The ids of a module that the `Fma` shape check reads.
#[derive(Default)]
struct ModuleIds {
    /// The `GLSL.std.450` import.
    glsl: Option<u32>,
    /// Each decorated variable's binding.
    bindings: HashMap<u32, u32>,
    /// Every id decorated `NoContraction`.
    no_contraction: HashSet<u32>,
    /// Each access chain's base variable.
    chain_bases: HashMap<u32, u32>,
    /// Each access chain's last index id.
    chain_last_indices: HashMap<u32, u32>,
    /// Each load's pointer.
    load_pointers: HashMap<u32, u32>,
    /// Each `OpConvertSToF` result's source.
    converts: HashMap<u32, u32>,
    /// Each `OpFMul` result's two operands.
    products: HashMap<u32, [u32; 2]>,
    /// Each 32-bit `OpConstant`'s value bits.
    constant_values: HashMap<u32, u32>,
    /// Each `OpPhi` result's incoming values.
    phi_inputs: HashMap<u32, Vec<u32>>,
    /// Every `OpExtInst`, as its result, set, instruction and arguments.
    ext_insts: Vec<ExtInst>,
}

/// One `OpExtInst`.
struct ExtInst {
    /// The result id.
    result: u32,
    /// The extended instruction set.
    set: u32,
    /// The instruction number within the set.
    instruction: u32,
    /// The arguments in order.
    arguments: Vec<u32>,
}

fn module_ids(words: &[u32]) -> ModuleIds {
    let mut ids = ModuleIds::default();

    let mut position = SPIRV_HEADER_WORDS;
    while position < words.len() {
        let word_count = (words[position] >> 16) as usize;
        let opcode = words[position] & 0xffff;
        let operands = &words[position + 1..position + word_count];

        match opcode {
            OP_EXT_INST_IMPORT => ids.glsl = Some(operands[0]),
            OP_DECORATE if operands[1] == DECORATION_BINDING => {
                ids.bindings.insert(operands[0], operands[2]);
            },
            OP_DECORATE if operands[1] == DECORATION_NO_CONTRACTION => {
                ids.no_contraction.insert(operands[0]);
            },
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                let last_index = operands[operands.len() - 1];
                ids.chain_bases.insert(operands[1], operands[2]);
                ids.chain_last_indices.insert(operands[1], last_index);
            },
            OP_LOAD => {
                ids.load_pointers.insert(operands[1], operands[2]);
            },
            OP_CONVERT_S_TO_F => {
                ids.converts.insert(operands[1], operands[2]);
            },
            OP_F_MUL => {
                ids.products.insert(operands[1], [operands[2], operands[3]]);
            },
            OP_CONSTANT if operands.len() == 3 => {
                ids.constant_values.insert(operands[1], operands[2]);
            },
            OP_PHI => {
                let inputs = operands[2..].iter().step_by(2).copied().collect();
                ids.phi_inputs.insert(operands[1], inputs);
            },
            OP_EXT_INST => {
                let arguments = operands[4..].to_vec();
                ids.ext_insts.push(ExtInst {
                    result: operands[1],
                    set: operands[2],
                    instruction: operands[3],
                    arguments,
                });
            },
            _ => {},
        }

        position += word_count;
    }

    ids
}

impl ModuleIds {
    /// The binding of the buffer `value` was loaded from, if it was loaded through an access chain.
    fn loaded_binding(&self, value: u32) -> Option<u32> {
        let pointer = self.load_pointers.get(&value)?;
        let base = self.chain_bases.get(pointer)?;
        self.bindings.get(base).copied()
    }

    /// The constant last index of the access chain `value` was loaded through.
    fn loaded_index(&self, value: u32) -> Option<u32> {
        let pointer = self.load_pointers.get(&value)?;
        let index = self.chain_last_indices.get(pointer)?;
        self.constant_values.get(index).copied()
    }

    /// Whether `value` is `source`, or a merge fed by it through any chain of `OpPhi`s.
    fn is_fed_by(&self, value: u32, source: u32) -> bool {
        if value == source {
            return true;
        }

        let Some(inputs) = self.phi_inputs.get(&value) else {
            return false;
        };
        inputs.iter().any(|&input| self.is_fed_by(input, source))
    }
}

#[test]
fn normalise_fma_sites_keep_expected_shape() {
    let words = spirv_words(&COLLAB_NORMALISE).expect("decompress collab_normalise");
    let ids = module_ids(&words);
    let glsl = ids.glsl.expect("collab_normalise imports GLSL.std.450");

    let fmas: Vec<&ExtInst> = ids
        .ext_insts
        .iter()
        .filter(|inst| (inst.set == glsl) & (inst.instruction == GLSL_FMA))
        .collect();
    assert_eq!(fmas.len(), WINDOW_TAPS, "expected one Fma per window tap");

    let mut previous: Option<u32> = None;

    for (index, fma) in fmas.iter().enumerate() {
        let pinned = ids.no_contraction.contains(&fma.result);
        assert!(pinned, "Fma {index} is not decorated NoContraction");

        let [origin, window, accumulator] = fma.arguments[..] else {
            panic!("Fma {index} does not take three arguments");
        };

        let origin_source = ids.converts.get(&origin).copied();
        let origin_binding = origin_source.and_then(|source| ids.loaded_binding(source));
        assert_eq!(
            origin_binding,
            Some(WSUM_BINDING),
            "Fma {index} does not take a converted weight-map word first"
        );

        let [tap_row, tap_col] = ids
            .products
            .get(&window)
            .copied()
            .unwrap_or_else(|| panic!("Fma {index} does not take a tap product second"));
        let row_binding = ids.loaded_binding(tap_row);
        let col_binding = ids.loaded_binding(tap_col);
        assert_eq!(row_binding, Some(KAISER_BINDING), "Fma {index} row tap");
        assert_eq!(col_binding, Some(KAISER_BINDING), "Fma {index} column tap");

        let tap = index as u32;
        let row_index = ids.loaded_index(tap_row);
        let col_index = ids.loaded_index(tap_col);
        assert_eq!(row_index, Some(tap / PATCH_SIZE), "Fma {index} row tap index");
        assert_eq!(col_index, Some(tap % PATCH_SIZE), "Fma {index} column tap index");

        match previous {
            None => {
                let start = ids.constant_values.get(&accumulator).copied();
                assert_eq!(start, Some(0), "the weight sum does not start from zero");
            },
            Some(previous_fma) => {
                let chained = ids.is_fed_by(accumulator, previous_fma);
                assert!(chained, "Fma {index} does not add onto Fma {}", index - 1);
            },
        }

        previous = Some(fma.result);
    }
}
