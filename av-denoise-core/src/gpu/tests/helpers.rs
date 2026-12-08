use half::f16;

use crate::gpu::shader_index::HELPER_PROBE;
use crate::gpu::{GpuClient, Launch};
use crate::testing::test_gpu_client;

/// Threads in one workgroup of the probe.
const BLOCK_1D: u32 = 256;

// Probe modes, matching the `MODE_*` constants beside the `helper_probe` shader.
const MODE_CLAMP_FAST: u32 = 0;
const MODE_TO_I32_FAST: u32 = 1;
const MODE_TO_U32_FAST: u32 = 2;
const MODE_FMA_F16: u32 = 3;
const MODE_PLANE_SUM: u32 = 4;
const MODE_PLANE_SHUFFLE_XOR: u32 = 5;
const MODE_ATOMIC_ADD: u32 = 6;
const MODE_LANE: u32 = 7;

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
        bindings: &[&input_buffer, &output_buffer],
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
fn atomic_add_relaxed_counts_every_thread() {
    let client = test_gpu_client();

    let outputs = run_probe(&client, MODE_ATOMIC_ADD, &[], BLOCK_1D);

    assert_eq!(outputs[0], BLOCK_1D);
}
