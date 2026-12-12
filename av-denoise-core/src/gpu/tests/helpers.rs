#[cfg(feature = "vulkan")]
use std::collections::{BTreeSet, HashMap};

use half::f16;

use super::kernels::BLOCK_1D;
use crate::collab::constants::dct8_basis;
use crate::gpu::parity::{assert_bits_eq, is_bit_exact};
#[cfg(feature = "vulkan")]
use crate::gpu::shader_index::PASS_STATS_FINISH_QUICK_1024;
use crate::gpu::shader_index::{
    DCT8_PROBE,
    HELPER_PROBE,
    SIZED_PROBE_NARROW,
    SIZED_PROBE_TILE,
    SUBGROUP_PROBE_FULL,
    SUBGROUP_PROBE_PARTIAL,
};
#[cfg(feature = "vulkan")]
use crate::gpu::spirv_words;
use crate::gpu::{GpuClient, KernelEntry, Launch};
use crate::testing::{PROBE_SUBGROUP_SIZE, probe_runs_pinned, test_gpu_client};

// Probe modes, matching the `MODE_*` constants beside the `helper_probe` shader.
const MODE_CLAMP_FAST: u32 = 0;
const MODE_TO_I32_FAST: u32 = 1;
const MODE_TO_U32_FAST: u32 = 2;
const MODE_FMA_F16: u32 = 3;
const MODE_PLANE_SUM: u32 = 4;
const MODE_PLANE_SHUFFLE_XOR: u32 = 5;
const MODE_ATOMIC_ADD: u32 = 6;
const MODE_LANE: u32 = 7;
const MODE_FMAX_FMIN: u32 = 8;
const MODE_UNROLL: u32 = 9;
const MODE_SYNC_CUBE: u32 = 10;
const MODE_SYNC_PLANE: u32 = 11;
const MODE_WORKGROUP_ATOMIC_ADD: u32 = 12;

// Subgroup probe modes, matching the `SUBGROUP_MODE_*` constants beside the `subgroup_probe` shader.
const SUBGROUP_MODE_SIZE: u32 = 0;
const SUBGROUP_MODE_ANY: u32 = 1;
const SUBGROUP_MODE_SHUFFLE_DOWN: u32 = 2;

/// The `subgroup_probe` voter past every thread, so no lane votes.
const NO_VOTER: u32 = u32::MAX;

/// The threads of one `dct8_probe` workgroup.
const DCT8_PROBE_THREADS: u32 = 64;

/// Outputs of [MODE_UNROLL], 25 flat steps then a nested 3 by 5 grid.
const UNROLL_OUTPUTS: u32 = 25 + 3 * 5;

/// The shared bins of [MODE_WORKGROUP_ATOMIC_ADD].
const ATOMIC_BINS: u32 = 4;

#[cfg(feature = "vulkan")]
const OP_CONSTANT: u32 = 43;
#[cfg(feature = "vulkan")]
const OP_CONTROL_BARRIER: u32 = 224;
#[cfg(feature = "vulkan")]
const OP_ATOMIC_LOAD: u32 = 227;
#[cfg(feature = "vulkan")]
const OP_ATOMIC_STORE: u32 = 228;
#[cfg(feature = "vulkan")]
const OP_ATOMIC_I_ADD: u32 = 234;

/// The `Workgroup` scope.
#[cfg(feature = "vulkan")]
const WORKGROUP_SCOPE: u32 = 2;

/// The `Device` scope.
#[cfg(feature = "vulkan")]
const DEVICE_SCOPE: u32 = 1;

/// The semantics for a workgroup atomic load, acquire on workgroup memory.
#[cfg(feature = "vulkan")]
const LOAD_SEMANTICS: u32 = 0x102;

/// The semantics for a workgroup atomic store, release on workgroup memory.
#[cfg(feature = "vulkan")]
const STORE_SEMANTICS: u32 = 0x104;

/// The semantics for a workgroup atomic add, acquire-release on workgroup memory.
#[cfg(feature = "vulkan")]
const ADD_SEMANTICS: u32 = 0x108;

/// `OpControlBarrier` operands for a workgroup barrier on workgroup memory with acquire-release.
#[cfg(feature = "vulkan")]
const WORKGROUP_BARRIER: [u32; 3] = [2, 2, 0x108];

/// `OpControlBarrier` operands for a subgroup barrier on workgroup memory with acquire-release.
#[cfg(feature = "vulkan")]
const SUBGROUP_BARRIER: [u32; 3] = [3, 3, 0x108];

/// Runs the probe in `mode` on `count` threads and returns its zero-initialised outputs.
fn run_probe(client: &GpuClient, mode: u32, inputs: &[f32], count: u32) -> Vec<u32> {
    let input_values = if inputs.is_empty() { &[0.0][..] } else { inputs };
    let input_buffer = client.upload(input_values).unwrap();
    let zeros = vec![0_u32; count as usize];
    let output_buffer = client.upload(&zeros).unwrap();

    let push = [mode, count];
    let launch = Launch {
        kernel: &HELPER_PROBE,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[input_buffer.whole(), output_buffer.whole()],
        groups: [count.div_ceil(BLOCK_1D), 1, 1],
    };
    client.dispatch(&launch).unwrap();

    client.read::<u32>(&output_buffer).unwrap()
}

/// The lane index of each of one workgroup's threads.
fn probe_lanes(client: &GpuClient) -> Vec<u32> {
    run_probe(client, MODE_LANE, &[], BLOCK_1D)
}

fn as_f32(bits: &[u32]) -> Vec<f32> {
    bits.iter().map(|bits| f32::from_bits(*bits)).collect()
}

/// Runs one workgroup of a `sized_probe` entry over 128 zeroed outputs.
fn run_sized_probe(client: &GpuClient, kernel: &'static KernelEntry) -> Vec<u32> {
    let zeros = vec![0_u32; 128];
    let output_buffer = client.upload(&zeros).unwrap();

    let launch = Launch {
        kernel,
        spec: &[],
        push: &[],
        bindings: &[output_buffer.whole()],
        groups: [1, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    client.read::<u32>(&output_buffer).unwrap()
}

/// The resolved operands of every `OpControlBarrier` in a SPIR-V module.
#[cfg(feature = "vulkan")]
fn control_barriers(words: &[u32]) -> BTreeSet<[u32; 3]> {
    let barriers = resolved_operands::<3>(words, OP_CONTROL_BARRIER, 0);

    barriers.into_iter().collect()
}

/// The opcode, scope and semantics of every atomic load, store and add in a SPIR-V module.
#[cfg(feature = "vulkan")]
fn atomic_scopes(words: &[u32]) -> BTreeSet<[u32; 3]> {
    // The scope follows the pointer, which follows the result type and id when there is a result.
    let loads = resolved_operands::<2>(words, OP_ATOMIC_LOAD, 3);
    let stores = resolved_operands::<2>(words, OP_ATOMIC_STORE, 1);
    let adds = resolved_operands::<2>(words, OP_ATOMIC_I_ADD, 3);

    let found = [
        (OP_ATOMIC_LOAD, loads),
        (OP_ATOMIC_STORE, stores),
        (OP_ATOMIC_I_ADD, adds),
    ];
    let mut atomics = BTreeSet::new();
    for (opcode, operands) in found {
        for [scope, semantics] in operands {
            atomics.insert([opcode, scope, semantics]);
        }
    }

    atomics
}

/// `N` constant operands of every `opcode` instruction, from operand `first` on.
#[cfg(feature = "vulkan")]
fn resolved_operands<const N: usize>(words: &[u32], opcode: u32, first: usize) -> Vec<[u32; N]> {
    let mut constants = HashMap::new();
    let mut found_ids = Vec::new();

    let mut position = 5;
    while position < words.len() {
        let word_count = (words[position] >> 16) as usize;
        let current = words[position] & 0xffff;
        let operands = &words[position + 1..position + word_count];
        if current == OP_CONSTANT {
            constants.insert(operands[1], operands[2]);
        } else if current == opcode {
            let ids: [u32; N] = std::array::from_fn(|index| operands[first + index]);
            found_ids.push(ids);
        }

        position += word_count;
    }

    found_ids.iter().map(|ids| ids.map(|id| constants[&id])).collect()
}

#[test]
fn clamp_fast_matches_clamp_inside_range() {
    let client = test_gpu_client();
    let inputs = [-1.0, 0.0, 0.5, 1.0, 2.0];

    let outputs = run_probe(&client, MODE_CLAMP_FAST, &inputs, inputs.len() as u32);
    let clamped = as_f32(&outputs);

    let expected: Vec<f32> = inputs.iter().map(|input| input.clamp(0.0, 1.0)).collect();
    assert_eq!(clamped, expected);
}

#[test]
fn to_i32_fast_truncates_toward_zero() {
    let client = test_gpu_client();
    let inputs = [2.7, -2.7];

    let outputs = run_probe(&client, MODE_TO_I32_FAST, &inputs, inputs.len() as u32);
    let truncated: Vec<i32> = outputs.iter().map(|bits| *bits as i32).collect();

    assert_eq!(truncated, [2, -2]);
}

#[test]
fn to_u32_fast_truncates() {
    let client = test_gpu_client();
    let inputs = [3.9];

    let outputs = run_probe(&client, MODE_TO_U32_FAST, &inputs, 1);

    assert_eq!(outputs, [3]);
}

/// The fused result 2^-20 is an f16 subnormal, so a driver that flushes f16 denormals fails this.
#[test]
fn fma_f16_rounds_once() {
    let client = test_gpu_client();
    let factor = 1.0 + 2.0_f32.powi(-10);
    let addend = -(1.0 + 2.0_f32.powi(-9));

    let outputs = run_probe(&client, MODE_FMA_F16, &[factor, factor, addend], 1);
    let fused = f32::from_bits(outputs[0]);

    let product = f16::from_f32(factor) * f16::from_f32(factor);
    let unfused = product + f16::from_f32(addend);
    assert_eq!(unfused.to_f32(), 0.0, "rounding twice loses the low bits");
    assert_eq!(fused, 2.0_f32.powi(-20));
}

#[test]
fn plane_sum_adds_every_lane() {
    let client = test_gpu_client();
    let lanes = probe_lanes(&client);
    let subgroup_size = lanes.iter().max().unwrap() + 1;

    let outputs = run_probe(&client, MODE_PLANE_SUM, &[], BLOCK_1D);
    let sums = as_f32(&outputs);

    let expected = (subgroup_size * (subgroup_size - 1) / 2) as f32;
    assert!(sums.iter().all(|sum| *sum == expected), "{sums:?}");
}

#[test]
fn plane_shuffle_xor_swaps_neighbours() {
    let client = test_gpu_client();
    let lanes = probe_lanes(&client);

    let outputs = run_probe(&client, MODE_PLANE_SHUFFLE_XOR, &[], BLOCK_1D);
    let neighbours = as_f32(&outputs);

    let expected: Vec<f32> = lanes.iter().map(|lane| (lane ^ 1) as f32).collect();
    assert_eq!(neighbours, expected);
}

#[test]
fn atomic_add_relaxed_counts_every_lane() {
    let client = test_gpu_client();

    let outputs = run_probe(&client, MODE_ATOMIC_ADD, &[], BLOCK_1D);

    assert_eq!(outputs[0], BLOCK_1D);
}

#[test]
fn fmax_and_fmin_match_glsl_on_finite_inputs() {
    let client = test_gpu_client();
    let pairs = [
        (1.0, 2.0),
        (-3.0, -1.0),
        (5.0, 5.0),
        (-0.5, 0.25),
        (1.0e30, -1.0e30),
        (f32::MIN_POSITIVE, 0.0),
    ];
    let inputs: Vec<f32> = pairs.iter().flat_map(|(left, right)| [*left, *right]).collect();

    let outputs = run_probe(&client, MODE_FMAX_FMIN, &inputs, inputs.len() as u32);
    let results = as_f32(&outputs);

    let expected: Vec<f32> = pairs
        .iter()
        .flat_map(|(left, right)| [left.max(*right), left.min(*right)])
        .collect();
    assert_eq!(results, expected);
}

#[test]
fn unroll_covers_ranges_up_to_25() {
    let client = test_gpu_client();

    let outputs = run_probe(&client, MODE_UNROLL, &[], UNROLL_OUTPUTS);

    let mut expected: Vec<u32> = (0..25).collect();
    for outer in 0..3 {
        for inner in 0..5 {
            expected.push(outer * 10 + inner);
        }
    }
    assert_eq!(outputs, expected);
}

#[test]
fn sync_cube_orders_shared_writes() {
    let client = test_gpu_client();

    let outputs = run_probe(&client, MODE_SYNC_CUBE, &[], BLOCK_1D);

    let expected: Vec<u32> = (0..BLOCK_1D).map(|index| (index + 1) % BLOCK_1D).collect();
    assert_eq!(outputs, expected);
}

#[test]
fn sync_plane_orders_shared_writes_within_a_subgroup() {
    let client = test_gpu_client();
    let lanes = probe_lanes(&client);

    let outputs = run_probe(&client, MODE_SYNC_PLANE, &[], BLOCK_1D);

    let expected: Vec<u32> = lanes.iter().map(|lane| lane ^ 1).collect();
    assert_eq!(outputs, expected);
}

#[test]
fn workgroup_atomic_add_counts_every_lane() {
    let client = test_gpu_client();

    let outputs = run_probe(&client, MODE_WORKGROUP_ATOMIC_ADD, &[], BLOCK_1D);

    let lanes_per_bin = BLOCK_1D / ATOMIC_BINS;
    let bins = &outputs[..ATOMIC_BINS as usize];
    assert!(bins.iter().all(|total| *total == lanes_per_bin), "{bins:?}");

    let rest = &outputs[ATOMIC_BINS as usize..];
    assert!(rest.iter().all(|word| *word == 0), "a lane past the bins wrote");
}

#[cfg(feature = "vulkan")]
#[test]
fn atomics_encode_workgroup_scopes_and_semantics() {
    let words = spirv_words(&HELPER_PROBE).unwrap();

    let atomics = atomic_scopes(&words);

    let expected = BTreeSet::from([
        [OP_ATOMIC_I_ADD, DEVICE_SCOPE, 0],
        [OP_ATOMIC_I_ADD, WORKGROUP_SCOPE, ADD_SEMANTICS],
        [OP_ATOMIC_LOAD, WORKGROUP_SCOPE, LOAD_SEMANTICS],
        [OP_ATOMIC_STORE, WORKGROUP_SCOPE, STORE_SEMANTICS],
    ]);
    assert_eq!(atomics, expected);
}

#[cfg(feature = "vulkan")]
#[test]
fn stats_finish_atomics_encode_workgroup_scopes_and_semantics() {
    let words = spirv_words(&PASS_STATS_FINISH_QUICK_1024).unwrap();

    let atomics = atomic_scopes(&words);

    let expected = BTreeSet::from([
        [OP_ATOMIC_I_ADD, WORKGROUP_SCOPE, ADD_SEMANTICS],
        [OP_ATOMIC_LOAD, WORKGROUP_SCOPE, LOAD_SEMANTICS],
        [OP_ATOMIC_STORE, WORKGROUP_SCOPE, STORE_SEMANTICS],
    ]);
    assert_eq!(atomics, expected);
}

#[cfg(feature = "vulkan")]
#[test]
fn barriers_encode_workgroup_scopes_and_semantics() {
    let words = spirv_words(&HELPER_PROBE).unwrap();

    let barriers = control_barriers(&words);

    let expected = BTreeSet::from([WORKGROUP_BARRIER, SUBGROUP_BARRIER]);
    assert_eq!(barriers, expected);
}

#[test]
fn sized_entries_emit_one_workgroup_size_per_row() {
    let client = test_gpu_client();

    let narrow = run_sized_probe(&client, &SIZED_PROBE_NARROW);
    let tile = run_sized_probe(&client, &SIZED_PROBE_TILE);

    assert_eq!(SIZED_PROBE_NARROW.workgroup, [64, 1, 1]);
    assert_eq!(SIZED_PROBE_TILE.workgroup, [8, 4, 1]);
    for (outputs, size) in [(narrow, 64), (tile, 32)] {
        let written = outputs.iter().filter(|value| **value == size).count();
        assert_eq!(written, size as usize);

        let untouched = outputs[size as usize..].iter().all(|value| *value == 0);
        assert!(untouched, "a {size} thread probe wrote past its threads");
    }
}

/// Runs one workgroup of a `subgroup_probe` entry over `words` zeroed outputs.
///
/// `push` holds the probe's mode, its shuffle delta and its voter.
fn run_subgroup_probe(
    client: &GpuClient,
    kernel: &'static KernelEntry,
    push: [u32; 3],
    words: u32,
) -> Vec<u32> {
    let zeros = vec![0_u32; words as usize];
    let output_buffer = client.upload(&zeros).unwrap();

    let launch = Launch {
        kernel,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[output_buffer.whole()],
        groups: [1, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    client.read::<u32>(&output_buffer).unwrap()
}

/// The 64-thread and the 32-thread `subgroup_probe` entries.
const SUBGROUP_PROBES: [&KernelEntry; 2] = [&SUBGROUP_PROBE_FULL, &SUBGROUP_PROBE_PARTIAL];

/// Whether `client` pins every subgroup probe to [PROBE_SUBGROUP_SIZE].
fn subgroup_probes_run_pinned(client: &GpuClient) -> bool {
    SUBGROUP_PROBES
        .iter()
        .all(|kernel| probe_runs_pinned(client, kernel))
}

#[test]
fn plane_shuffle_down_reads_the_lane_above() {
    let client = test_gpu_client();
    if !subgroup_probes_run_pinned(&client) {
        return;
    }

    for kernel in SUBGROUP_PROBES {
        let threads = kernel.workgroup[0];

        for delta in [1, 3] {
            let push = [SUBGROUP_MODE_SHUFFLE_DOWN, delta, NO_VOTER];
            let outputs = run_subgroup_probe(&client, kernel, push, threads);
            let sources = as_f32(&outputs);

            // A lane whose source is past the last thread reads an undefined value.
            let defined = (threads - delta) as usize;
            let expected: Vec<f32> = (delta..threads).map(|lane| lane as f32).collect();
            assert_eq!(sources[..defined], expected, "{} delta {delta}", kernel.name);
        }
    }
}

#[test]
fn plane_any_sees_every_active_lane() {
    let client = test_gpu_client();
    if !subgroup_probes_run_pinned(&client) {
        return;
    }

    for kernel in SUBGROUP_PROBES {
        let threads = kernel.workgroup[0];

        let last_lane_votes = [SUBGROUP_MODE_ANY, 0, threads - 1];
        let votes = run_subgroup_probe(&client, kernel, last_lane_votes, threads);
        let expected = vec![1_u32; threads as usize];
        assert_eq!(votes, expected, "{} with the last lane voting", kernel.name);

        let nobody_votes = [SUBGROUP_MODE_ANY, 0, NO_VOTER];
        let votes = run_subgroup_probe(&client, kernel, nobody_votes, threads);
        let expected = vec![0_u32; threads as usize];
        assert_eq!(votes, expected, "{} with no lane voting", kernel.name);
    }
}

#[test]
fn partial_subgroup_pin_runs_with_32_active_lanes() {
    let client = test_gpu_client();
    if !subgroup_probes_run_pinned(&client) {
        return;
    }

    for kernel in SUBGROUP_PROBES {
        let threads = kernel.workgroup[0];

        let push = [SUBGROUP_MODE_SIZE, 0, NO_VOTER];
        let outputs = run_subgroup_probe(&client, kernel, push, 2 * threads);

        for record in outputs.chunks(2) {
            assert_eq!(record, [PROBE_SUBGROUP_SIZE, threads], "{}", kernel.name);
        }
    }

    assert_eq!(SUBGROUP_PROBE_PARTIAL.workgroup, [32, 1, 1]);
}

/// Every impulse, so each basis column is checked on its own, plus three mixed lines.
fn dct8_lines() -> Vec<[f32; 8]> {
    let mut lines = Vec::new();
    for position in 0..8 {
        let mut impulse = [0.0_f32; 8];
        impulse[position] = 1.0;
        lines.push(impulse);
    }

    let ramp = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0].map(|step: f32| step / 7.0);
    lines.push(ramp);
    lines.push([0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5]);
    lines.push([0.31, 0.29, 0.35, 0.62, 0.66, 0.30, 0.28, 0.33]);
    lines
}

/// Runs `dct8_probe` over `lines`, with the inverse after the forward transform when `round_trip`
/// is set.
fn run_dct8_probe(client: &GpuClient, lines: &[[f32; 8]], round_trip: bool) -> Vec<[f32; 8]> {
    let flat: Vec<f32> = lines.iter().flatten().copied().collect();
    let buffer = client.upload(&flat).unwrap();

    let count = lines.len() as u32;
    let push = [count, u32::from(round_trip)];
    let launch = Launch {
        kernel: &DCT8_PROBE,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[buffer.whole()],
        groups: [count.div_ceil(DCT8_PROBE_THREADS), 1, 1],
    };
    client.dispatch(&launch).unwrap();

    let values = client.read::<f32>(&buffer).unwrap();
    let (chunks, _remainder) = values.as_chunks::<8>();
    chunks.to_vec()
}

/// The basis entry at `row` and `col` as the shader holds it, rounded to f32.
fn f32_tap(row: usize, col: usize) -> f32 {
    dct8_basis(row as u32, col as u32) as f32
}

fn f32_basis(row: usize, col: usize) -> f64 {
    let entry = f32_tap(row, col);
    f64::from(entry)
}

/// Lines of seeded values between 0 and 1, on top of [dct8_lines].
fn seeded_dct8_lines() -> Vec<[f32; 8]> {
    let mut lines = dct8_lines();
    let mut state = 0x9e37_79b9_u32;

    for _ in 0..53 {
        let mut line = [0.0_f32; 8];
        for value in line.iter_mut() {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let unit = (state >> 8) as f32;
            *value = unit / (1 << 24) as f32;
        }
        lines.push(line);
    }

    lines
}

/// The forward transform of `line` in the shader's order, one fused multiply add per tap.
fn fused_forward(line: &[f32; 8]) -> [f32; 8] {
    let mut coefficients = [0.0_f32; 8];

    for pair in 0..4 {
        let even_row = 2 * pair;
        let odd_row = even_row + 1;
        let mut even_sum = 0.0_f32;
        let mut odd_sum = 0.0_f32;

        for col in 0..4 {
            let pair_sum = line[col] + line[7 - col];
            let pair_diff = line[col] - line[7 - col];
            let even_tap = f32_tap(even_row, col);
            let odd_tap = f32_tap(odd_row, col);
            even_sum = pair_sum.mul_add(even_tap, even_sum);
            odd_sum = pair_diff.mul_add(odd_tap, odd_sum);
        }

        coefficients[even_row] = even_sum;
        coefficients[odd_row] = odd_sum;
    }

    coefficients
}

/// The inverse transform of `coefficients` in the shader's order, one fused multiply add per tap.
fn fused_inverse(coefficients: &[f32; 8]) -> [f32; 8] {
    let mut line = [0.0_f32; 8];

    for col in 0..4 {
        let mut even_sum = 0.0_f32;
        let mut odd_sum = 0.0_f32;

        for pair in 0..4 {
            let even_row = 2 * pair;
            let odd_row = even_row + 1;
            let even_tap = f32_tap(even_row, col);
            let odd_tap = f32_tap(odd_row, col);
            even_sum = coefficients[even_row].mul_add(even_tap, even_sum);
            odd_sum = coefficients[odd_row].mul_add(odd_tap, odd_sum);
        }

        line[col] = even_sum + odd_sum;
        line[7 - col] = even_sum - odd_sum;
    }

    line
}

fn line_bits(lines: &[[f32; 8]]) -> Vec<u32> {
    lines.iter().flatten().map(|value| value.to_bits()).collect()
}

/// The forward transform of `line` in f64 through the f32 basis.
fn host_forward(line: &[f32; 8]) -> [f32; 8] {
    let mut coefficients = [0.0_f32; 8];
    for (row, coefficient) in coefficients.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        for (col, value) in line.iter().enumerate() {
            sum += f32_basis(row, col) * f64::from(*value);
        }
        *coefficient = sum as f32;
    }

    coefficients
}

/// The inverse transform of `coefficients` in f64 through the f32 basis.
fn host_inverse(coefficients: &[f32; 8]) -> [f32; 8] {
    let mut line = [0.0_f32; 8];
    for (col, value) in line.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        for (row, coefficient) in coefficients.iter().enumerate() {
            sum += f32_basis(row, col) * f64::from(*coefficient);
        }
        *value = sum as f32;
    }

    line
}

/// The gap between `magnitude` and the next f32 above it.
fn ulp(magnitude: f32) -> f32 {
    let next = f32::from_bits(magnitude.to_bits() + 1);
    next - magnitude
}

/// Panics unless every value of `got` is within 2 ULP of the largest value of `expected`.
fn assert_within_two_ulp(label: &str, expected: &[f32; 8], got: &[f32; 8]) {
    let peak = expected.iter().fold(0.0_f32, |peak, value| peak.max(value.abs()));
    let tolerance = 2.0 * ulp(peak);

    for (position, (expected, got)) in expected.iter().zip(got).enumerate() {
        let gap = (expected - got).abs();
        assert!(
            gap <= tolerance,
            "{label} position {position}: expected {expected}, got {got}, gap {gap} past {tolerance}"
        );
    }
}

#[test]
fn dct8_forward_matches_the_basis_product() {
    let client = test_gpu_client();
    let lines = dct8_lines();

    let coefficients = run_dct8_probe(&client, &lines, false);

    for (index, (line, got)) in lines.iter().zip(&coefficients).enumerate() {
        let expected = host_forward(line);
        let label = format!("line {index}");
        assert_within_two_ulp(&label, &expected, got);
    }
}

#[test]
fn dct8_inverse_round_trips_forward() {
    let client = test_gpu_client();
    let lines = dct8_lines();

    let coefficients = run_dct8_probe(&client, &lines, false);
    let round_trips = run_dct8_probe(&client, &lines, true);

    let cases = lines.iter().zip(&coefficients).zip(&round_trips);
    for (index, ((line, coefficients), got)) in cases.enumerate() {
        let expected = host_inverse(coefficients);
        let label = format!("line {index}");
        assert_within_two_ulp(&label, &expected, got);
        assert_within_two_ulp(&label, line, got);
    }
}

#[test]
fn dct8_matches_the_fused_host_chain_bit_for_bit() {
    let client = test_gpu_client();
    if !is_bit_exact(client.api()) {
        return;
    }

    let lines = seeded_dct8_lines();
    let coefficients = run_dct8_probe(&client, &lines, false);
    let round_trips = run_dct8_probe(&client, &lines, true);

    let expected_coefficients: Vec<[f32; 8]> = lines.iter().map(fused_forward).collect();
    let expected_round_trips: Vec<[f32; 8]> = expected_coefficients.iter().map(fused_inverse).collect();

    let expected_bits = line_bits(&expected_coefficients);
    let got_bits = line_bits(&coefficients);
    assert_bits_eq("the dct8 forward", &expected_bits, &got_bits);

    let expected_bits = line_bits(&expected_round_trips);
    let got_bits = line_bits(&round_trips);
    assert_bits_eq("the dct8 round trip", &expected_bits, &got_bits);
}
