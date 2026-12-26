#![cfg(feature = "vulkan")]

use std::collections::{HashMap, HashSet};

use crate::collab::aggregate::{CollabAccumulators, CollabFrame};
use crate::collab::constants::{WEIGHT_GAIN, kaiser_window};
use crate::collab::{CollabClientExt, PATCH_SIZE};
use crate::gpu::shader_index::COLLAB_NORMALISE;
use crate::gpu::{WORD_BYTES, spirv_words};
use crate::testing::test_gpu_client;

/// The words of the SPIR-V module header.
const SPIRV_HEADER_WORDS: usize = 5;

/// The SPIR-V opcode of `OpExtInstImport`.
const OP_EXT_INST_IMPORT: u32 = 11;

/// The SPIR-V opcode of `OpExtInst`.
const OP_EXT_INST: u32 = 12;

/// The SPIR-V opcode of `OpConstant`.
const OP_CONSTANT: u32 = 43;

/// The SPIR-V opcode of `OpVariable`.
const OP_VARIABLE: u32 = 59;

/// The SPIR-V opcode of `OpLoad`.
const OP_LOAD: u32 = 61;

/// The SPIR-V opcode of `OpAccessChain`.
const OP_ACCESS_CHAIN: u32 = 65;

/// The SPIR-V opcode of `OpInBoundsAccessChain`.
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;

/// The SPIR-V opcode of `OpDecorate`.
const OP_DECORATE: u32 = 71;

/// The SPIR-V opcode of `OpFMul`.
const OP_F_MUL: u32 = 133;

/// The SPIR-V opcode of `OpControlBarrier`.
const OP_CONTROL_BARRIER: u32 = 224;

/// The SPIR-V opcode of `OpPhi`.
const OP_PHI: u32 = 245;

/// The SPIR-V storage class `Workgroup`.
const STORAGE_CLASS_WORKGROUP: u32 = 4;

/// The SPIR-V decoration `Binding`.
const DECORATION_BINDING: u32 = 33;

/// The SPIR-V decoration `NoContraction`.
const DECORATION_NO_CONTRACTION: u32 = 42;

/// The `GLSL.std.450` instruction number of `Fma`.
const GLSL_FMA: u32 = 50;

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
    /// Every `Workgroup` storage variable id.
    workgroup_vars: HashSet<u32>,
    /// Every id decorated `NoContraction`.
    no_contraction: HashSet<u32>,
    /// Each access chain's base variable.
    chain_bases: HashMap<u32, u32>,
    /// Each access chain's last index id.
    chain_last_indices: HashMap<u32, u32>,
    /// Each load's pointer.
    load_pointers: HashMap<u32, u32>,
    /// Each `OpFMul` result's two operands.
    products: HashMap<u32, [u32; 2]>,
    /// Each 32-bit `OpConstant`'s value bits.
    constant_values: HashMap<u32, u32>,
    /// Each `OpPhi` result's incoming values.
    phi_inputs: HashMap<u32, Vec<u32>>,
    /// Every `OpExtInst`, as its result, set, instruction and arguments.
    ext_insts: Vec<ExtInst>,
    /// Count of `OpControlBarrier` instructions in the module.
    barriers: usize,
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
            OP_VARIABLE if operands[2] == STORAGE_CLASS_WORKGROUP => {
                ids.workgroup_vars.insert(operands[1]);
            },
            OP_LOAD => {
                ids.load_pointers.insert(operands[1], operands[2]);
            },
            OP_F_MUL => {
                ids.products.insert(operands[1], [operands[2], operands[3]]);
            },
            OP_CONTROL_BARRIER => {
                ids.barriers += 1;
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

    /// Whether `value` was loaded through an access chain rooted at a `Workgroup` variable.
    fn is_workgroup_load(&self, value: u32) -> bool {
        let Some(pointer) = self.load_pointers.get(&value) else {
            return false;
        };
        let Some(base) = self.chain_bases.get(pointer) else {
            return false;
        };

        self.workgroup_vars.contains(base)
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

    assert!(
        ids.barriers >= 1,
        "collab_normalise must synchronise its workgroup tile"
    );

    let fmas: Vec<&ExtInst> = ids
        .ext_insts
        .iter()
        .filter(|inst| (inst.set == glsl) & (inst.instruction == GLSL_FMA))
        .collect();
    assert_eq!(fmas.len(), WINDOW_TAPS, "expected one Fma per window tap");

    let mut previous: Option<u32> = None;
    let mut kaiser_load_ids = HashSet::new();

    for (index, fma) in fmas.iter().enumerate() {
        let pinned = ids.no_contraction.contains(&fma.result);
        assert!(pinned, "Fma {index} is not decorated NoContraction");

        let [origin, window, accumulator] = fma.arguments[..] else {
            panic!("Fma {index} does not take three arguments");
        };

        let from_tile = ids.is_workgroup_load(origin);
        assert!(
            from_tile,
            "Fma {index} does not take a workgroup-tiled weight first"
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
        kaiser_load_ids.insert(tap_row);
        kaiser_load_ids.insert(tap_col);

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

    assert!(
        kaiser_load_ids.len() <= PATCH_SIZE as usize,
        "expected kaiser taps to be cached in registers, saw {} distinct loads",
        kaiser_load_ids.len()
    );
}

fn mix_u32(index: u32, seed: u32) -> u32 {
    let mut value = index.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
    value ^= value >> 16;
    value = value.wrapping_mul(0x7FEB_352D);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846C_A68B);
    value ^ (value >> 16)
}

fn host_normalise(
    accum: &[i32],
    wsum: &[i32],
    kaiser: &[f32; PATCH_SIZE as usize],
    frame: CollabFrame,
    region: u32,
) -> Vec<f32> {
    let pixels = frame.pixels() as usize;
    let channels = frame.channels as usize;
    let frame_offset = region as usize * pixels;
    let width = frame.width as usize;
    let height = frame.height as usize;
    let mut output = vec![0.0_f32; pixels * channels];

    for y in 0..height {
        for x in 0..width {
            let mut weight_total = 0.0_f32;
            for row in 0..PATCH_SIZE as usize {
                if y >= row {
                    let line = frame_offset + (y - row) * width;
                    let tap_row = kaiser[row];

                    for col in 0..PATCH_SIZE as usize {
                        if x >= col {
                            let origin = wsum[line + x - col] as f32;
                            let tap = tap_row * kaiser[col];
                            weight_total = origin.mul_add(tap, weight_total);
                        }
                    }
                }
            }

            let local_pixel = y * width + x;
            let pixel = frame_offset + local_pixel;
            for channel in 0..channels {
                let accumulated = accum[pixel * channels + channel] as f32;
                let value = if weight_total != 0.0 {
                    let gained = accumulated * WEIGHT_GAIN;
                    gained / weight_total
                } else {
                    accumulated
                };
                output[local_pixel * channels + channel] = value;
            }
        }
    }

    output
}

/// Panics unless every float in `got` is within `max_ulps` of `want`.
fn assert_ulps_le(label: &str, want: &[f32], got: &[f32], max_ulps: u32) {
    assert_eq!(want.len(), got.len(), "{label}: plane lengths differ");

    for (index, (&expected, &actual)) in want.iter().zip(got).enumerate() {
        let same_sign = expected.is_sign_positive() == actual.is_sign_positive();
        let expected_bits = expected.to_bits();
        let actual_bits = actual.to_bits();
        let ulps = expected_bits.abs_diff(actual_bits);
        let ok = (expected == 0.0 && actual == 0.0) || (same_sign && ulps <= max_ulps);
        assert!(
            ok,
            "{label}: word {index} differs by {ulps} ULPs (want {expected}, got {actual})"
        );
    }
}

fn verify_normalise_shape_case(frame: CollabFrame, regions: u32, region: u32, seed: u32) {
    let client = test_gpu_client();
    let pixels = frame.pixels() as usize;
    let channels = frame.channels as usize;
    let ring_pixels = pixels * regions as usize;
    let accum_host: Vec<i32> = (0..ring_pixels * channels)
        .map(|index| {
            let mixed = mix_u32(index as u32, seed);
            (mixed % 200_001) as i32 - 100_000
        })
        .collect();
    let wsum_host: Vec<i32> = (0..ring_pixels)
        .map(|index| {
            let mixed = mix_u32(index as u32, seed + 17);
            (mixed % 4096) as i32 + 1
        })
        .collect();
    let kaiser = kaiser_window(2.0);
    let taps = kaiser.as_slice();

    let accum = client.upload(&accum_host).expect("upload accum");
    let wsum = client.upload_read_only(&wsum_host).expect("upload wsum");
    let kaiser_buf = client.upload_read_only(taps).expect("upload kaiser");
    let output_bytes = (pixels * channels) as u64 * WORD_BYTES;
    let output = client.alloc(output_bytes).expect("allocate output");
    let accumulators = CollabAccumulators {
        accum: &accum,
        wsum: &wsum,
    };
    let frame_offset = region * frame.pixels();

    let queued = client.run_collab_normalise(&accumulators, &kaiser_buf, &output, frame_offset, frame);
    queued.expect("normalise queues");

    let got_plane: Vec<f32> = client.read(&output).expect("read output");
    let got_accum: Vec<i32> = client.read(&accum).expect("read accum");
    let got_wsum: Vec<i32> = client.read(&wsum).expect("read wsum");
    let want_plane = host_normalise(&accum_host, &wsum_host, &kaiser, frame, region);

    let label = format!(
        "{}x{} c{} r{}/{}",
        frame.width, frame.height, frame.channels, region, regions
    );
    assert_ulps_le(&label, &want_plane, &got_plane, 2);

    let mut want_accum = accum_host;
    let clear_start = region as usize * pixels * channels;
    let clear_end = clear_start + pixels * channels;
    want_accum[clear_start..clear_end].fill(0);
    assert_eq!(got_accum, want_accum, "{label}: accum clear mismatch");
    assert_eq!(got_wsum, wsum_host, "{label}: wsum must remain untouched");
}

#[test]
fn normalise_matches_host_for_odd_and_sub_workgroup_dimensions() {
    let shapes = [
        (1, 1),
        (1, 10),
        (5, 3),
        (7, 7),
        (13, 6),
        (31, 7),
        (31, 11),
        (32, 8),
        (33, 9),
        (37, 29),
        (40, 1),
        (64, 7),
        (65, 17),
    ];

    for (index, &(width, height)) in shapes.iter().enumerate() {
        for channels in [1u32, 2] {
            let frame = CollabFrame {
                width,
                height,
                channels,
            };
            let regions = 2;
            let region = (index as u32 + channels) % regions;
            let seed = index as u32 * 31 + channels * 7;
            verify_normalise_shape_case(frame, regions, region, seed);
        }
    }
}

#[test]
fn normalise_clamps_border_halo_weights_to_zero() {
    let frame = CollabFrame {
        width: 39,
        height: 15,
        channels: 1,
    };
    let pixels = frame.pixels() as usize;
    let accum_host = vec![100_000_i32; pixels * 3];
    let mut wsum_host = vec![99_999_i32; pixels * 3];
    let middle_start = pixels;
    let middle_end = pixels * 2;
    wsum_host[middle_start..middle_end].fill(10);

    let client = test_gpu_client();
    let kaiser = kaiser_window(2.0);
    let taps = kaiser.as_slice();
    let accum = client.upload(&accum_host).expect("upload accum");
    let wsum = client.upload_read_only(&wsum_host).expect("upload wsum");
    let kaiser_buf = client.upload_read_only(taps).expect("upload kaiser");
    let output_bytes = pixels as u64 * WORD_BYTES;
    let output = client.alloc(output_bytes).expect("allocate output");
    let accumulators = CollabAccumulators {
        accum: &accum,
        wsum: &wsum,
    };

    let frame_offset = frame.pixels();
    let queued = client.run_collab_normalise(&accumulators, &kaiser_buf, &output, frame_offset, frame);
    queued.expect("normalise queues");

    let got_plane: Vec<f32> = client.read(&output).expect("read output");
    let want_plane = host_normalise(&accum_host, &wsum_host, &kaiser, frame, 1);
    assert_ulps_le("border halo clamp", &want_plane, &got_plane, 2);
}
