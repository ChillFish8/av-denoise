use cubecl::prelude::*;
use half::f16;

use crate::engine::{BLOCK_1D, MAX_GRID_1D};
use crate::gpu::GpuClient;
use crate::gpu::parity::cubecl_client;
use crate::nlmeans::gpu::cast::cast_slot_f16;
use crate::nlmeans::kernels::gpu_cast_f16;
use crate::nlmeans::tests::reference::NLM_PARITY_SIZES;
use crate::testing::test_gpu_client;

/// Slots in the rings of each parity case.
const RING_SLOTS: u32 = 3;

/// Values in the slot of the strided case, more than one pass of the capped grid covers.
const STRIDED_SLOT_LEN: u32 = 65535 * 256 + 1003;

/// The f16 every value outside the cast slot keeps.
const SENTINEL: f16 = f16::from_f32_const(-1.0);

/// The scales [hashed_values] cycles through. The last one passes the largest finite f16.
const VALUE_SCALES: [f32; 3] = [1.0, 1000.0, 131_072.0];

const GOLDEN_RATIO_HASH: u32 = 2_654_435_761;

/// A cast of one slot of an f32 ring into the same slot of an f16 ring.
#[derive(Debug, Clone, Copy)]
struct SlotCast {
    /// Values in one slot of either ring.
    slot_len: u32,
    /// Slots in either ring.
    slots: u32,
    /// The slot cast.
    slot: u32,
}

impl SlotCast {
    fn ring_len(&self) -> usize {
        (self.slot_len * self.slots) as usize
    }

    /// The first value of the cast slot.
    fn offset(&self) -> u32 {
        self.slot * self.slot_len
    }

    fn holds(&self, index: usize) -> bool {
        let start = self.offset() as usize;
        let end = start + self.slot_len as usize;

        (start..end).contains(&index)
    }
}

/// `count` hashed values, centred on 0 and spread over each of [VALUE_SCALES] in turn.
fn hashed_values(count: usize) -> Vec<f32> {
    (0..count as u32)
        .map(|index| {
            let hash = index.wrapping_mul(GOLDEN_RATIO_HASH);
            let top_bits = hash >> 8;
            let unit = top_bits as f32 / (1 << 24) as f32;
            let scale = VALUE_SCALES[index as usize % VALUE_SCALES.len()];

            (unit - 0.5) * 2.0 * scale
        })
        .collect()
}

/// The f16 ring the cast leaves, as bits, with every value outside the slot still [SENTINEL].
fn host_cast(cast: SlotCast, source: &[f32]) -> Vec<u16> {
    source
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let half = if cast.holds(index) {
                f16::from_f32(*value)
            } else {
                SENTINEL
            };
            half.to_bits()
        })
        .collect()
}

/// Runs `cast` through CubeCL's `gpu_cast_f16` on the production grid and reads the f16 ring.
fn run_cubecl(cast: SlotCast, source: &[f32]) -> Vec<u16> {
    let client = cubecl_client();
    let ring_len = cast.ring_len();
    let offset = cast.offset();
    let grid = cast.slot_len.div_ceil(BLOCK_1D).min(MAX_GRID_1D);
    let total_threads = grid * BLOCK_1D;
    let cube_count = CubeCount::new_1d(grid);
    let cube_dim = CubeDim::new_1d(BLOCK_1D);

    let source_bytes = f32::as_bytes(source);
    let source_handle = client.create_from_slice(source_bytes);
    let sentinel = vec![SENTINEL; ring_len];
    let target_bytes = f16::as_bytes(&sentinel);
    let target_handle = client.create_from_slice(target_bytes);

    unsafe {
        let source_arg = BufferArg::from_raw_parts(source_handle, ring_len);
        let target_arg = BufferArg::from_raw_parts(target_handle.clone(), ring_len);

        gpu_cast_f16::launch_unchecked(
            &client,
            cube_count,
            cube_dim,
            source_arg,
            target_arg,
            offset,
            cast.slot_len,
            total_threads,
        );
    }

    let read = client.read_one(target_handle).expect("read the cubecl ring");
    bytemuck::pod_collect_to_vec(&read)
}

/// Runs `cast` through [cast_slot_f16] and reads the f16 ring.
fn run_rust_gpu(client: &GpuClient, cast: SlotCast, source: &[f32]) -> Vec<u16> {
    let ring_len = cast.ring_len();
    let offset = cast.offset();
    let source_buffer = client.upload(source).unwrap();
    let sentinel = vec![SENTINEL; ring_len];
    let target = client.upload(&sentinel).unwrap();

    cast_slot_f16(client, &source_buffer, &target, offset, cast.slot_len).unwrap();

    client.read::<u16>(&target).unwrap()
}

fn assert_same_halves(label: &str, expected: &[u16], got: &[u16]) {
    assert_eq!(expected.len(), got.len(), "{label}: length");

    let mismatch = expected.iter().zip(got).position(|(want, have)| want != have);
    if let Some(index) = mismatch {
        let want = expected[index];
        let have = got[index];
        panic!("{label}: half {index} is {have:#06x}, expected {want:#06x}");
    }
}

/// Checks `cast` writes the same bits as CubeCL and the host, untouched slots included.
fn check_cast(client: &GpuClient, label: &str, cast: SlotCast) {
    let ring_len = cast.ring_len();
    let source = hashed_values(ring_len);

    let host = host_cast(cast, &source);
    let expected = run_cubecl(cast, &source);
    let got = run_rust_gpu(client, cast, &source);

    let cubecl_label = format!("{label} cubecl");
    assert_same_halves(&cubecl_label, &expected, &got);

    let host_label = format!("{label} host");
    assert_same_halves(&host_label, &host, &got);
}

/// Inputs on every rounding edge of an f32 to f16 cast.
fn rounding_inputs() -> Vec<f32> {
    let half_ulp_at_one = 2.0_f32.powi(-11);
    let half_smallest_subnormal = 2.0_f32.powi(-25);

    vec![
        1.0 + half_ulp_at_one,
        1.0 + 3.0 * half_ulp_at_one,
        -(1.0 + half_ulp_at_one),
        half_smallest_subnormal,
        3.0 * half_smallest_subnormal,
        65504.0,
        65519.99,
        65520.0,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ]
}

#[test]
fn cast_f16_matches_cubecl() {
    let client = test_gpu_client();

    for (width, height) in NLM_PARITY_SIZES {
        for channels in [1, 2] {
            let slot_len = width * height * channels;

            for slot in [0, 1] {
                let cast = SlotCast {
                    slot_len,
                    slots: RING_SLOTS,
                    slot,
                };
                let label = format!("{width}x{height}_c{channels} slot {slot}");
                check_cast(&client, &label, cast);
            }
        }
    }
}

#[test]
fn cast_f16_strided_grid_matches_cubecl() {
    let client = test_gpu_client();
    let cast = SlotCast {
        slot_len: STRIDED_SLOT_LEN,
        slots: 2,
        slot: 1,
    };

    check_cast(&client, "strided", cast);
}

#[test]
fn cast_f16_rounds_to_nearest_even() {
    let client = test_gpu_client();
    let inputs = rounding_inputs();
    let length = inputs.len() as u32;
    let source = client.upload(&inputs).unwrap();
    let target_bytes = u64::from(length) * size_of::<f16>() as u64;
    let target = client.alloc(target_bytes).unwrap();

    cast_slot_f16(&client, &source, &target, 0, length).unwrap();

    let got = client.read::<u16>(&target).unwrap();
    for (input, bits) in inputs.iter().zip(got) {
        let half = f16::from_bits(bits);
        if input.is_nan() {
            assert!(half.is_nan(), "NaN cast to {bits:#06x}");
            continue;
        }

        let expected = f16::from_f32(*input);
        let expected_bits = expected.to_bits();
        assert_eq!(
            bits, expected_bits,
            "{input:e} cast to {half}, expected {expected}"
        );
    }
}
