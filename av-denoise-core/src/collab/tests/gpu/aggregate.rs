use bytemuck::Pod;

use super::COLLAB_PARITY_SIZES;
use crate::collab::PATCH_SIZE;
use crate::collab::geometry::{ref_pos, refs_along};
use crate::collab::gpu::aggregate::{CollabAccumulators, CollabFrame};
use crate::collab::kernels::aggregate::{ACCUM_SCALE, WEIGHT_GAIN, kaiser_window, spread_weight_map};
use crate::collab::tests::aggregate::{
    NormaliseCase,
    NormaliseOutput,
    ZeroCase,
    ZeroOutput,
    check_a_zero_weight_sum_returns_the_accumulator_rather_than_a_nan,
    check_normalise_cancels_the_fixed_point_scale,
    check_normalise_divides_one_accumulator_by_the_other,
    check_normalise_spreads_each_origin_through_the_window,
    check_normalise_zeroes_the_accumulator_region_and_leaves_the_weight_map,
    check_zero_accum_clears_both_buffers,
    check_zero_accum_clears_every_slot_of_a_buffer_past_the_grid_clamp,
    normalise_on_cubecl,
    zero_on_cubecl,
};
use crate::collab::tests::helpers::noisy_flat_field;
use crate::gpu::parity::{FieldBound, assert_bits_eq, assert_fma_field_parity};
use crate::gpu::shader_index::COLLAB_SCATTER_PROBE;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES};
use crate::testing::test_gpu_client;

/// The pixels of one patch.
const PATCH_PIXELS: usize = (PATCH_SIZE * PATCH_SIZE) as usize;

/// The words of one `collab_scatter_probe` patch record, its x, y, frame slot and weight bits.
const PROBE_PATCH_WORDS: usize = 4;

/// The regions of every parity ring.
const PARITY_REGIONS: u32 = 3;

/// The region every parity launch reads or clears, so a region sits on either side of it.
const PARITY_REGION: u32 = 1;

/// The side of the top-left corner whose origins carry no weight, so its pixels sum to zero.
const ZERO_CORNER: u32 = 12;

/// The gap allowed between CubeCL's and rust-gpu's normalised pixels, per channel.
///
/// rust-gpu rounds each of the 64 weight taps once, while a driver may split CubeCL's `Fma` and
/// round each product too. The partial sums then differ, so each of the 63 adds can also round
/// apart by up to one ULP. The taps are never negative, so the weight sum moves by at most
/// `64 * 2^-24 + 63 * 2^-23`, about 1.1e-5 of itself. A pixel is `accum * 5 / weight`, so it moves
/// by the same share plus one ULP from the divide.
///
/// RADV keeps CubeCL's taps fused and the planes match bit for bit. The bound covers a driver that
/// splits them.
const NORMALISE_BOUNDS: [FieldBound; 2] = [FieldBound::relative(1.2e-5), FieldBound::relative(1.2e-5)];

fn upload<T: Pod>(client: &GpuClient, values: &[T]) -> GpuBuffer {
    client.upload(values).expect("upload a buffer")
}

fn upload_read_only<T: Pod>(client: &GpuClient, values: &[T]) -> GpuBuffer {
    client
        .upload_read_only(values)
        .expect("upload a read-only buffer")
}

fn alloc_words(client: &GpuClient, words: usize) -> GpuBuffer {
    let bytes = words as u64 * WORD_BYTES;
    client.alloc(bytes).expect("allocate a buffer")
}

fn normalise_on_rust_gpu(case: &NormaliseCase) -> NormaliseOutput {
    let client = test_gpu_client();
    let accum = upload(&client, case.accum);
    let wsum = upload_read_only(&client, case.wsum);
    let taps = case.kaiser.as_slice();
    let kaiser = upload_read_only(&client, taps);
    let frame = CollabFrame {
        width: case.width,
        height: case.height,
        channels: case.channels,
    };
    let frame_len = case.pixels() * case.channels as usize;
    let output = alloc_words(&client, frame_len);
    let accumulators = CollabAccumulators {
        accum: &accum,
        wsum: &wsum,
    };
    let frame_offset = case.region * frame.pixels();

    let queued = client.run_collab_normalise(&accumulators, &kaiser, &output, frame_offset, frame);
    queued.expect("normalise queues");

    let plane = client.read(&output).expect("read the plane");
    let accum = client.read(&accum).expect("read accum");
    let wsum = client.read(&wsum).expect("read wsum");

    NormaliseOutput { plane, accum, wsum }
}

fn zero_on_rust_gpu(case: &ZeroCase) -> ZeroOutput {
    let client = test_gpu_client();
    let accum = upload(&client, case.accum);
    let wsum = upload(&client, case.wsum);
    let accumulators = CollabAccumulators {
        accum: &accum,
        wsum: &wsum,
    };
    let frame_offset = case.region * case.pixels;

    let queued = client.run_collab_zero_accum(&accumulators, frame_offset, case.pixels, case.channels);
    queued.expect("the zero queues");

    let accum = client.read(&accum).expect("read accum");
    let wsum = client.read(&wsum).expect("read wsum");

    ZeroOutput { accum, wsum }
}

#[test]
fn normalise_divides_one_accumulator_by_the_other_on_rust_gpu() {
    check_normalise_divides_one_accumulator_by_the_other(normalise_on_rust_gpu);
}

#[test]
fn normalise_cancels_the_fixed_point_scale_on_rust_gpu() {
    check_normalise_cancels_the_fixed_point_scale(normalise_on_rust_gpu);
}

#[test]
fn normalise_spreads_each_origin_through_the_window_on_rust_gpu() {
    check_normalise_spreads_each_origin_through_the_window(normalise_on_rust_gpu);
}

#[test]
fn a_zero_weight_sum_returns_the_accumulator_rather_than_a_nan_on_rust_gpu() {
    check_a_zero_weight_sum_returns_the_accumulator_rather_than_a_nan(normalise_on_rust_gpu);
}

#[test]
fn normalise_zeroes_the_accumulator_region_and_leaves_the_weight_map_on_rust_gpu() {
    check_normalise_zeroes_the_accumulator_region_and_leaves_the_weight_map(normalise_on_rust_gpu);
}

#[test]
fn zero_accum_clears_both_buffers_on_rust_gpu() {
    check_zero_accum_clears_both_buffers(zero_on_rust_gpu);
}

#[test]
fn zero_accum_clears_every_slot_of_a_buffer_past_the_grid_clamp_on_rust_gpu() {
    check_zero_accum_clears_every_slot_of_a_buffer_past_the_grid_clamp(zero_on_rust_gpu);
}

#[test]
fn wrappers_refuse_three_channels_and_short_buffers_on_rust_gpu() {
    let client = test_gpu_client();
    let accum = alloc_words(&client, 64);
    let wsum = alloc_words(&client, 32);
    let kaiser = alloc_words(&client, PATCH_SIZE as usize);
    let output = alloc_words(&client, 64);
    let accumulators = CollabAccumulators {
        accum: &accum,
        wsum: &wsum,
    };
    let frame = CollabFrame {
        width: 8,
        height: 4,
        channels: 2,
    };
    let short_wsum = alloc_words(&client, 31);
    let short_kaiser = alloc_words(&client, 7);
    let short_output = alloc_words(&client, 63);
    let short_accumulators = CollabAccumulators {
        accum: &accum,
        wsum: &short_wsum,
    };
    let three = CollabFrame { channels: 3, ..frame };

    let chroma_fits = client.run_collab_normalise(&accumulators, &kaiser, &output, 0, frame);
    let three_channels = client.run_collab_normalise(&accumulators, &kaiser, &output, 0, three);
    let past_the_end = client.run_collab_normalise(&accumulators, &kaiser, &output, 1, frame);
    let wsum_short = client.run_collab_normalise(&short_accumulators, &kaiser, &output, 0, frame);
    let kaiser_short = client.run_collab_normalise(&accumulators, &short_kaiser, &output, 0, frame);
    let output_short = client.run_collab_normalise(&accumulators, &kaiser, &short_output, 0, frame);
    let zero_three_channels = client.run_collab_zero_accum(&accumulators, 0, 16, 3);
    let zero_past_the_end = client.run_collab_zero_accum(&accumulators, 1, 32, 2);
    let zero_wsum_short = client.run_collab_zero_accum(&short_accumulators, 0, 32, 2);

    assert!(chroma_fits.is_ok());
    assert!(matches!(three_channels, Err(GpuError::ChannelCount { .. })));
    assert!(matches!(zero_three_channels, Err(GpuError::ChannelCount { .. })));

    let too_short = [
        past_the_end,
        wsum_short,
        kaiser_short,
        output_short,
        zero_past_the_end,
        zero_wsum_short,
    ];
    for (index, refused) in too_short.into_iter().enumerate() {
        let is_mismatch = matches!(refused, Err(GpuError::LaunchMismatch { .. }));
        assert!(is_mismatch, "short buffer case {index} was not refused");
    }
}

/// A well-mixed hash of `index` under `seed`.
fn hash(index: u32, seed: u32) -> u32 {
    let mut value = index.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
    value ^= value >> 16;
    value = value.wrapping_mul(0x7FEB_352D);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846C_A68B);
    value ^ (value >> 16)
}

/// The words of both accumulators over a whole ring.
struct RingWords {
    /// Every region's accumulators, `channels` words per pixel.
    accum: Vec<i32>,
    /// Every region's patch-weight map, one word per pixel.
    wsum: Vec<i32>,
}

/// A ring of [PARITY_REGIONS] regions shaped like a real pass.
///
/// Every origin in the top-left [ZERO_CORNER] square of each region carries no weight, so those
/// pixels take the zero-weight branch.
fn parity_ring(width: u32, height: u32, channels: u32) -> RingWords {
    let pixels = width * height;
    let accum_len = pixels * channels * PARITY_REGIONS;
    let wsum_len = pixels * PARITY_REGIONS;

    let accum = (0..accum_len)
        .map(|index| (hash(index, 1) % 1_000_000_000) as i32)
        .collect();
    let wsum = (0..wsum_len)
        .map(|index| {
            let pixel = index % pixels;
            let in_corner = (pixel % width < ZERO_CORNER) & (pixel / width < ZERO_CORNER);
            if in_corner {
                return 0;
            }

            (hash(index, 2) % 4_000_000) as i32
        })
        .collect();

    RingWords { accum, wsum }
}

fn as_words(values: &[i32]) -> &[u32] {
    bytemuck::cast_slice(values)
}

#[test]
fn zero_accum_matches_cubecl() {
    for (width, height) in COLLAB_PARITY_SIZES {
        for channels in [1u32, 2] {
            let label = format!("{width}x{height} c{channels}");
            let ring = parity_ring(width, height, channels);
            let pixels = width * height;
            let case = ZeroCase {
                accum: &ring.accum,
                wsum: &ring.wsum,
                pixels,
                channels,
                region: PARITY_REGION,
            };

            let expected = zero_on_cubecl(&case);
            let got = zero_on_rust_gpu(&case);

            let accum_label = format!("{label} accum");
            let wsum_label = format!("{label} wsum");
            let expected_accum = as_words(&expected.accum);
            let got_accum = as_words(&got.accum);
            let expected_wsum = as_words(&expected.wsum);
            let got_wsum = as_words(&got.wsum);
            assert_bits_eq(&accum_label, expected_accum, got_accum);
            assert_bits_eq(&wsum_label, expected_wsum, got_wsum);

            let accum_region = (pixels * channels) as usize;
            let accum_start = PARITY_REGION as usize * accum_region;
            let wsum_start = (PARITY_REGION * pixels) as usize;
            let mut want_accum = ring.accum.clone();
            let mut want_wsum = ring.wsum.clone();
            want_accum[accum_start..accum_start + accum_region].fill(0);
            want_wsum[wsum_start..wsum_start + pixels as usize].fill(0);
            assert!(
                got.accum == want_accum,
                "{label}: accum is not zero over just the region"
            );
            assert!(
                got.wsum == want_wsum,
                "{label}: wsum is not zero over just the region"
            );
        }
    }
}

#[test]
fn normalise_matches_cubecl() {
    let api = test_gpu_client().api();
    let kaiser = kaiser_window(2.0);

    for (width, height) in COLLAB_PARITY_SIZES {
        for channels in [1u32, 2] {
            let label = format!("{width}x{height} c{channels}");
            let ring = parity_ring(width, height, channels);
            let case = NormaliseCase {
                accum: &ring.accum,
                wsum: &ring.wsum,
                kaiser: &kaiser,
                width,
                height,
                channels,
                region: PARITY_REGION,
            };

            let expected = normalise_on_cubecl(&case);
            let got = normalise_on_rust_gpu(&case);

            let accum_label = format!("{label} accum");
            let expected_accum = as_words(&expected.accum);
            let got_accum = as_words(&got.accum);
            assert_bits_eq(&accum_label, expected_accum, got_accum);

            let region = (width * height * channels) as usize;
            let start = PARITY_REGION as usize * region;
            let zeroed = got.accum[start..start + region].iter().all(|&word| word == 0);
            assert!(zeroed, "{label}: the read region of accum is not zeroed");
            assert!(got.wsum == ring.wsum, "{label}: wsum changed");
            assert!(expected.wsum == ring.wsum, "{label}: CubeCL's wsum changed");

            let plane_label = format!("{label} plane");
            let bounds = &NORMALISE_BOUNDS[..channels as usize];
            assert_fma_field_parity(api, &plane_label, &expected.plane, &got.plane, bounds);
        }
    }
}

/// One member patch the scatter probe adds.
struct ProbePatch {
    /// The patch's left column.
    x: u32,
    /// The patch's top row.
    y: u32,
    /// The ring region the patch lands in.
    slot: u32,
    /// The group weight the patch carries.
    weight: f32,
    /// The patch's 64 pixels per channel, channel by channel.
    values: Vec<f32>,
}

/// The accumulator ring a probe run scatters into.
#[derive(Clone, Copy)]
struct ProbeRing {
    /// The frame of every region.
    frame: CollabFrame,
    /// The regions of the ring.
    slots: u32,
}

impl ProbeRing {
    fn pixels(&self) -> usize {
        self.frame.pixels() as usize
    }

    fn channels(&self) -> usize {
        self.frame.channels as usize
    }
}

/// The accumulators after a probe run, then each region's normalised frame.
struct ProbeOutput {
    /// Every region's accumulators after the scatter.
    accum: Vec<i32>,
    /// Every region's patch-weight map after the scatter.
    wsum: Vec<i32>,
    /// Each region's finished frame, `channels` words per pixel.
    planes: Vec<Vec<f32>>,
}

/// Zeroes the ring, scatters `patches` through `collab_scatter_probe` and normalises each region,
/// all on rust-gpu.
fn scatter_on_rust_gpu(
    ring: ProbeRing,
    patches: &[ProbePatch],
    kaiser: &[f32; PATCH_SIZE as usize],
    accum_scale: f32,
) -> ProbeOutput {
    let client = test_gpu_client();
    let pixels = ring.frame.pixels();
    let channels = ring.frame.channels;
    let ring_pixels = ring.pixels() * ring.slots as usize;
    let accum_words = ring_pixels * ring.channels();
    let plane_words = ring.pixels() * ring.channels();
    let accum = alloc_words(&client, accum_words);
    let wsum = alloc_words(&client, ring_pixels);
    let accumulators = CollabAccumulators {
        accum: &accum,
        wsum: &wsum,
    };

    for slot in 0..ring.slots {
        let frame_offset = slot * pixels;
        let queued = client.run_collab_zero_accum(&accumulators, frame_offset, pixels, channels);
        queued.expect("the zero queues");
    }

    let records: Vec<u32> = patches
        .iter()
        .flat_map(|patch| -> [u32; PROBE_PATCH_WORDS] {
            let weight_bits = patch.weight.to_bits();
            [patch.x, patch.y, patch.slot, weight_bits]
        })
        .collect();
    let values: Vec<f32> = patches
        .iter()
        .flat_map(|patch| patch.values.iter().copied())
        .collect();
    let records = upload_read_only(&client, &records);
    let values = upload_read_only(&client, &values);
    let taps = kaiser.as_slice();
    let kaiser = upload_read_only(&client, taps);

    let spec = [ring.frame.width, channels, pixels];
    let push = [accum_scale];
    let bindings = [
        records.whole(),
        values.whole(),
        kaiser.whole(),
        accum.whole(),
        wsum.whole(),
    ];
    let launch = Launch {
        kernel: &COLLAB_SCATTER_PROBE,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [patches.len() as u32, 1, 1],
    };
    client.dispatch(&launch).expect("the scatter probe queues");

    let accum_after = client.read(&accum).expect("read accum");
    let wsum_after = client.read(&wsum).expect("read wsum");

    let mut planes = Vec::with_capacity(ring.slots as usize);
    for slot in 0..ring.slots {
        let output = alloc_words(&client, plane_words);
        let frame_offset = slot * pixels;
        let queued = client.run_collab_normalise(&accumulators, &kaiser, &output, frame_offset, ring.frame);
        queued.expect("normalise queues");

        let plane = client.read(&output).expect("read the plane");
        planes.push(plane);
    }

    ProbeOutput {
        accum: accum_after,
        wsum: wsum_after,
        planes,
    }
}

/// The top-left pixel of one patch.
#[derive(Clone, Copy)]
struct PatchOrigin {
    /// The patch's left column.
    x: u32,
    /// The patch's top row.
    y: u32,
}

/// The 64 pixels per channel of the patch at `origin` of `frame`, channel by channel.
fn copy_patch(frame: &[f32], ring: ProbeRing, origin: PatchOrigin) -> Vec<f32> {
    let width = ring.frame.width as usize;
    let channels = ring.channels();
    let mut values = Vec::with_capacity(PATCH_PIXELS * channels);

    for channel in 0..channels {
        for tid in 0..PATCH_PIXELS {
            let row = tid / PATCH_SIZE as usize;
            let col = tid % PATCH_SIZE as usize;
            let pixel = (origin.y as usize + row) * width + origin.x as usize + col;
            values.push(frame[pixel * channels + channel]);
        }
    }

    values
}

/// Every reference origin of the step grid.
fn reference_origins(frame: CollabFrame) -> Vec<PatchOrigin> {
    let refs_x = refs_along(frame.width);
    let refs_y = refs_along(frame.height);
    let mut origins = Vec::new();

    for ref_y in 0..refs_y {
        for ref_x in 0..refs_x {
            let x = ref_pos(ref_x, frame.width);
            let y = ref_pos(ref_y, frame.height);
            origins.push(PatchOrigin { x, y });
        }
    }

    origins
}

/// `count` member origins per reference, each within 9 pixels of it and inside the frame.
fn member_origins(frame: CollabFrame, count: u32, seed: u32) -> Vec<PatchOrigin> {
    let last_x = (frame.width - PATCH_SIZE) as i64;
    let last_y = (frame.height - PATCH_SIZE) as i64;
    let references = reference_origins(frame);
    let mut members = Vec::new();

    for (index, reference) in references.into_iter().enumerate() {
        for member in 0..count {
            let key = index as u32 * count + member;
            let shift_x = (hash(key, seed) % 19) as i64 - 9;
            let shift_y = (hash(key, seed + 1) % 19) as i64 - 9;
            let shifted_x = reference.x as i64 + shift_x;
            let shifted_y = reference.y as i64 + shift_y;
            let x = shifted_x.clamp(0, last_x) as u32;
            let y = shifted_y.clamp(0, last_y) as u32;
            members.push(PatchOrigin { x, y });
        }
    }

    members
}

/// A weight between 1/64 and 1 in steps of 1/64, so it is exact at any power-of-two scale.
fn dyadic_weight(key: u32, seed: u32) -> f32 {
    let step = hash(key, seed) % 64 + 1;
    step as f32 / 64.0
}

/// Every reference patch and `members` member patches per reference, each a copy of `frame` at its
/// own origin, in region `slot`.
fn copied_patches(frame: &[f32], ring: ProbeRing, members: u32, slot: u32) -> Vec<ProbePatch> {
    let references = reference_origins(ring.frame);
    let member_list = member_origins(ring.frame, members, slot + 7);
    let mut patches = Vec::new();

    for (key, origin) in references.into_iter().chain(member_list).enumerate() {
        let values = copy_patch(frame, ring, origin);
        let weight = dyadic_weight(key as u32, slot + 3);
        patches.push(ProbePatch {
            x: origin.x,
            y: origin.y,
            slot,
            weight,
            values,
        });
    }

    patches
}

/// The host sum of `patches` into the accumulators, for an all-ones window.
///
/// Every value and weight is dyadic, so each contribution is a whole number at `accum_scale` and
/// the sums are exact.
fn host_accumulators(ring: ProbeRing, patches: &[ProbePatch], accum_scale: f32) -> RingWords {
    let pixels = ring.pixels();
    let channels = ring.channels();
    let width = ring.frame.width as usize;
    let mut accum = vec![0i64; pixels * channels * ring.slots as usize];
    let mut wsum = vec![0i64; pixels * ring.slots as usize];

    for patch in patches {
        let region = patch.slot as usize * pixels;
        let origin = region + patch.y as usize * width + patch.x as usize;
        let weight_fixed = patch.weight as f64 * accum_scale as f64 * WEIGHT_GAIN as f64;
        assert_eq!(weight_fixed.fract(), 0.0, "a weight is not whole in fixed point");
        wsum[origin] += weight_fixed as i64;

        for channel in 0..channels {
            for tid in 0..PATCH_PIXELS {
                let row = tid / PATCH_SIZE as usize;
                let col = tid % PATCH_SIZE as usize;
                let pixel = origin + row * width + col;
                let value = patch.values[channel * PATCH_PIXELS + tid] as f64;
                let fixed = value * patch.weight as f64 * accum_scale as f64;
                assert_eq!(fixed.fract(), 0.0, "a value is not whole in fixed point");
                accum[pixel * channels + channel] += fixed as i64;
            }
        }
    }

    let accum = accum.into_iter().map(|word| word as i32).collect();
    let wsum = wsum.into_iter().map(|word| word as i32).collect();

    RingWords { accum, wsum }
}

/// A frame of `channels` words per pixel, each a multiple of 1/256.
fn dyadic_frame(frame: CollabFrame, seed: u32) -> Vec<f32> {
    let len = frame.pixels() * frame.channels;
    (0..len)
        .map(|index| (hash(index, seed) % 256) as f32 / 256.0)
        .collect()
}

/// Panics unless every pixel of `got` is within `tolerance` of `want`.
fn assert_plane_near(label: &str, want: &[f32], got: &[f32], tolerance: f32) {
    assert_eq!(want.len(), got.len(), "{label}: the plane lengths differ");

    for (index, (&want, &got)) in want.iter().zip(got).enumerate() {
        assert!(
            (want - got).abs() <= tolerance,
            "{label}: word {index} came back {got}, want {want}"
        );
    }
}

#[test]
fn scatter_round_trip_on_rust_gpu() {
    let kaiser = kaiser_window(0.0);

    for channels in [1u32, 2] {
        let frame = CollabFrame {
            width: 37,
            height: 29,
            channels,
        };
        let ring = ProbeRing { frame, slots: 2 };
        let mut patches = Vec::new();
        let mut frames = Vec::new();
        for slot in 0..ring.slots {
            let source = dyadic_frame(frame, slot + 11);
            let slot_patches = copied_patches(&source, ring, 3, slot);
            patches.extend(slot_patches);
            frames.push(source);
        }

        let output = scatter_on_rust_gpu(ring, &patches, &kaiser, ACCUM_SCALE);
        let want = host_accumulators(ring, &patches, ACCUM_SCALE);

        let label = format!("c{channels}");
        let accum_label = format!("{label} accum");
        let wsum_label = format!("{label} wsum");
        let want_accum_words = as_words(&want.accum);
        let got_accum_words = as_words(&output.accum);
        let want_wsum_words = as_words(&want.wsum);
        let got_wsum_words = as_words(&output.wsum);
        assert_bits_eq(&accum_label, want_accum_words, got_accum_words);
        assert_bits_eq(&wsum_label, want_wsum_words, got_wsum_words);

        for (slot, (source, plane)) in frames.iter().zip(&output.planes).enumerate() {
            let plane_label = format!("{label} slot {slot}");
            assert_plane_near(&plane_label, source, plane, 1e-6);
        }
    }
}

/// Mirrors the CubeCL host checks of `to_fixed` and `to_fixed_weight`.
///
/// At a scale of 1 each value lands in `accum` as its own rounded, clamped self. The weights clamp
/// between 0 and 1, and a weight too small for `accum` still counts in `wsum`.
#[test]
fn to_fixed_rounds_and_clamps_on_rust_gpu() {
    let kaiser = kaiser_window(0.0);
    let frame = CollabFrame {
        width: PATCH_SIZE,
        height: PATCH_SIZE,
        channels: 1,
    };
    let ring = ProbeRing { frame, slots: 4 };
    let table = [0.6f32, 0.4, -0.6, -0.4, 7.0, -9.0, 4.9, 1.2];
    let table_len = table.len();
    let values: Vec<f32> = (0..PATCH_PIXELS).map(|tid| table[tid % table_len]).collect();
    let zeros = vec![0.0f32; PATCH_PIXELS];
    let weights = [1.0f32, 4.0, -1.0];
    let mut patches = Vec::new();
    for (slot, weight) in weights.into_iter().enumerate() {
        let patch_values = if slot == 0 { values.clone() } else { zeros.clone() };
        patches.push(ProbePatch {
            x: 0,
            y: 0,
            slot: slot as u32,
            weight,
            values: patch_values,
        });
    }

    let output = scatter_on_rust_gpu(ring, &patches, &kaiser, 1.0);

    let want_accum: Vec<i32> = values
        .iter()
        .map(|value| value.clamp(-5.0, 5.0).round() as i32)
        .collect();
    assert_eq!(output.accum[..PATCH_PIXELS], want_accum[..]);

    let pixels = ring.pixels();
    let origins = [0, pixels, 2 * pixels];
    let origin_weights = origins.map(|origin| output.wsum[origin]);
    assert_eq!(
        origin_weights,
        [5, 5, 0],
        "weights 1, 4 and -1 clamp between 0 and 1"
    );

    let scale = 65_536.0f32;
    let tiny = ProbePatch {
        x: 0,
        y: 0,
        slot: 3,
        weight: 0.3 / scale,
        values: vec![1.0; PATCH_PIXELS],
    };
    let tiny_patches = [tiny];
    let tiny_output = scatter_on_rust_gpu(ring, &tiny_patches, &kaiser, scale);
    let tiny_start = 3 * pixels;

    assert!(tiny_output.accum[tiny_start..].iter().all(|&word| word == 0));
    assert_eq!(tiny_output.wsum[tiny_start], 2);
}

#[test]
fn scattering_every_member_reproduces_the_input_on_rust_gpu() {
    let frame = CollabFrame {
        width: 48,
        height: 40,
        channels: 1,
    };
    let ring = ProbeRing { frame, slots: 1 };
    let source = noisy_flat_field(frame.width, frame.height, 0.5, 0.05);
    let patches = copied_patches(&source, ring, 7, 0);
    let kaiser = kaiser_window(2.0);

    let output = scatter_on_rust_gpu(ring, &patches, &kaiser, ACCUM_SCALE);

    for (idx, (&want, &have)) in source.iter().zip(&output.planes[0]).enumerate() {
        assert!(
            (want - have).abs() < 1e-4,
            "idx={idx}: want {want} got {have}, the scatter moved a pixel"
        );
    }
}

/// Every patch adds its weight once, at its own origin.
#[test]
fn every_patch_weight_lands_at_its_origin_on_rust_gpu() {
    let frame = CollabFrame {
        width: 64,
        height: 64,
        channels: 1,
    };
    let ring = ProbeRing { frame, slots: 1 };
    let source = noisy_flat_field(frame.width, frame.height, 0.5, 0.02);
    let patches = copied_patches(&source, ring, 7, 0);
    let kaiser = kaiser_window(0.0);

    let output = scatter_on_rust_gpu(ring, &patches, &kaiser, ACCUM_SCALE);

    let mut want_map = vec![0i32; ring.pixels()];
    for patch in &patches {
        let origin = (patch.y * frame.width + patch.x) as usize;
        let fixed = patch.weight * ACCUM_SCALE * WEIGHT_GAIN;
        want_map[origin] += fixed as i32;
    }
    assert_eq!(output.wsum, want_map, "a patch's weight missed its origin");
}

/// A window applied to the value but not the weight would pull pixels toward zero, hardest at the
/// patch edges. Flat content shows that exactly, since the weighted mean of one value is that value.
#[test]
fn the_aggregation_window_leaves_flat_content_flat_on_rust_gpu() {
    let frame = CollabFrame {
        width: 64,
        height: 64,
        channels: 1,
    };
    let ring = ProbeRing { frame, slots: 1 };
    let level = 0.5f32;
    let source = vec![level; ring.pixels()];
    let patches = copied_patches(&source, ring, 7, 0);
    let kaiser = kaiser_window(2.0);

    let output = scatter_on_rust_gpu(ring, &patches, &kaiser, ACCUM_SCALE);
    let spread = spread_weight_map(&output.wsum, frame.width, frame.height, &kaiser);

    for (idx, (&got, &weight)) in output.planes[0].iter().zip(&spread).enumerate() {
        assert!(weight > 0.0, "pixel {idx} collected no weight at all");
        assert!(
            (got - level).abs() < 1e-3,
            "pixel {idx} came back at {got}, not the {level} every patch carried",
        );
    }
}

/// Each member carries its reference's pixels, so a pixel blends different values and the window
/// changes how much each counts.
#[test]
fn the_aggregation_window_reweights_the_blend_on_rust_gpu() {
    let frame = CollabFrame {
        width: 64,
        height: 64,
        channels: 1,
    };
    let ring = ProbeRing { frame, slots: 1 };
    let source = noisy_flat_field(frame.width, frame.height, 0.5, 0.05);
    let references = reference_origins(frame);
    let members = member_origins(frame, 3, 5);
    let mut patches = Vec::new();
    for (key, member) in members.into_iter().enumerate() {
        let reference = references[key / 3];
        let values = copy_patch(&source, ring, reference);
        let weight = dyadic_weight(key as u32, 9);
        patches.push(ProbePatch {
            x: member.x,
            y: member.y,
            slot: 0,
            weight,
            values,
        });
    }

    let uniform_window = kaiser_window(0.0);
    let tapered_window = kaiser_window(2.0);
    let uniform = scatter_on_rust_gpu(ring, &patches, &uniform_window, ACCUM_SCALE);
    let windowed = scatter_on_rust_gpu(ring, &patches, &tapered_window, ACCUM_SCALE);

    let moved = uniform.planes[0]
        .iter()
        .zip(&windowed.planes[0])
        .filter(|(uniform_value, windowed_value)| (*uniform_value - *windowed_value).abs() > 1e-4)
        .count();
    assert!(
        moved > ring.pixels() / 100,
        "expected the taper to move a real share of the plane, only {moved} of {} pixels moved",
        ring.pixels(),
    );
}
