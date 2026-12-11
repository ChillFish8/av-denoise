use crate::engine::SampleFormat;
use crate::engine::gpu_io::{self, GpuEgressSource, GpuIngestTarget};
use crate::gpu::parity::{
    METAL_CODE_TOLERANCE,
    METAL_F32_TOLERANCE,
    assert_bits_eq,
    assert_within,
    is_bit_exact,
};
use crate::gpu::{GpuApi, GpuBuffer, GpuClient, GpuError};
use crate::testing::test_gpu_client;

const GOLDEN_RATIO_HASH: u32 = 2_654_435_761;

/// Fills every word a kernel must leave alone, so a stray write shows up as a mismatch.
const SENTINEL: u32 = 0xDEAD_BEEF;

/// Width and height of each copy case. The last one is past the grid cap, so copy runs the stride loop.
const COPY_SIZES: [(u32, u32); 3] = [(1920, 1080), (641, 359), (4100, 4100)];

fn hashed_words(count: usize, seed: u32) -> Vec<u32> {
    (0..count as u32)
        .map(|index| (index ^ seed).wrapping_mul(GOLDEN_RATIO_HASH))
        .collect()
}

/// Sample codes where the first three pixels are always 0, `max` and `max - 1`.
fn codes(pixels: usize, channel: u16, max: u16) -> Vec<u16> {
    let modulus = max as u32 + 1;
    let mut codes: Vec<u16> = (0..pixels)
        .map(|pixel| ((pixel as u32 * 37 + channel as u32 * 11) % modulus) as u16)
        .collect();

    let extremes = [0, max, max - 1];
    for (code, extreme) in codes.iter_mut().zip(extremes) {
        *code = extreme;
    }

    codes
}

fn encode(codes: &[u16], format: SampleFormat) -> Vec<u8> {
    let mut bytes: Vec<u8> = match format {
        SampleFormat::U8 => codes.iter().map(|&code| code as u8).collect(),
        SampleFormat::U16 { .. } => codes.iter().flat_map(|code| code.to_le_bytes()).collect(),
        SampleFormat::F32 => unreachable!("encode is only for word formats"),
    };
    let padded = bytes.len().div_ceil(4) * 4;
    bytes.resize(padded, 0);

    bytes
}

/// The GPU divide is not correctly rounded, so a sample can differ from the host by a few units in
/// the last place.
fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());

    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = expected.abs() * f32::EPSILON * 4.0;
        let difference = (actual - expected).abs();
        assert!(
            difference <= tolerance,
            "sample {index}: got {actual}, expected {expected}"
        );
    }
}

/// An interleaved frame whose first pixels hit below zero, zero, one, above one and the top two codes.
fn egress_frame(pixels: usize, channels: u32, format: SampleFormat) -> Vec<f32> {
    let max = format.max_value();
    let extremes = [
        -0.5,
        0.0,
        1.0,
        1.5,
        (max - 0.4) / max,
        (max - 1.0) / max,
        (max - 0.6) / max,
    ];

    let mut frame = vec![0.0f32; pixels * channels as usize];
    for pixel in 0..pixels {
        for lane in 0..channels as usize {
            let index = pixel * channels as usize + lane;
            let value = if pixel < extremes.len() {
                extremes[(pixel + lane) % extremes.len()]
            } else {
                ((index * 7919) % 1000) as f32 / 900.0 - 0.05
            };
            frame[index] = value;
        }
    }

    frame
}

fn bytes_per_sample(format: SampleFormat) -> usize {
    match format {
        SampleFormat::U8 => 1,
        _ => 2,
    }
}

/// The host quantisation, a clamp then a round half up.
fn quantise_planes(frame: &[f32], channels: u32, format: SampleFormat) -> Vec<Vec<u8>> {
    let pixels = frame.len() / channels as usize;
    let max = format.max_value();

    (0..channels as usize)
        .map(|channel| {
            let mut plane = Vec::new();
            for pixel in 0..pixels {
                let value = frame[pixel * channels as usize + channel].clamp(0.0, 1.0);
                let code = (value * max + 0.5) as u32;
                match format {
                    SampleFormat::U8 => plane.push(code as u8),
                    _ => plane.extend_from_slice(&(code as u16).to_le_bytes()),
                }
            }

            plane
        })
        .collect()
}

#[test]
fn copy_words_matches_the_host_oracle() {
    let gpu = test_gpu_client();

    for (width, height) in COPY_SIZES {
        let words = (width * height) as usize;
        let source_words = hashed_words(words, 3);
        let target_words = vec![SENTINEL; words + 7];

        let mut expected = source_words.clone();
        expected.extend_from_slice(&[SENTINEL; 7]);

        let gpu_source = gpu.upload(&source_words).unwrap();
        let gpu_target = gpu.upload(&target_words).unwrap();
        gpu_io::copy(&gpu, &gpu_source, &gpu_target, words).unwrap();
        let got = gpu.read::<u32>(&gpu_target).unwrap();

        let case = format!("copy words {width}x{height}");
        assert_bits_eq(&case, &expected, &got);
    }
}

#[test]
fn ingest_rejects_three_channels() {
    let gpu = test_gpu_client();
    let plane = gpu.alloc(64).unwrap();
    let ring = gpu.alloc(64 * 3).unwrap();
    let placeholder = gpu.alloc(4).unwrap();
    let target = GpuIngestTarget {
        ring: &ring,
        offset: 0,
        pixels: 16,
        channels: 3,
        bias: 0.0,
    };

    let planes = [plane.clone(), plane.clone(), plane];
    let result = gpu_io::ingest(&gpu, &planes, SampleFormat::F32, &placeholder, target);

    assert!(matches!(
        result,
        Err(GpuError::ChannelCount {
            name: "ingest_f32",
            channels: 3
        })
    ));
}

#[test]
fn egress_rejects_zero_channels() {
    let gpu = test_gpu_client();
    let frame = gpu.alloc(64).unwrap();
    let placeholder = gpu.alloc(4).unwrap();
    let source = GpuEgressSource {
        frame: &frame,
        pixels: 16,
        channels: 0,
        bias: 0.0,
    };

    let result = gpu_io::egress(&gpu, source, &[], SampleFormat::U8, &placeholder);

    assert!(matches!(
        result,
        Err(GpuError::ChannelCount {
            name: "egress_words",
            channels: 0
        })
    ));
}

#[test]
fn ingest_of_an_empty_frame_still_rejects_three_channels() {
    let gpu = test_gpu_client();
    let ring = gpu.alloc(64).unwrap();
    let placeholder = gpu.alloc(4).unwrap();
    let target = GpuIngestTarget {
        ring: &ring,
        offset: 0,
        pixels: 0,
        channels: 3,
        bias: 0.0,
    };

    let format = SampleFormat::U16 { depth: 10 };
    let result = gpu_io::ingest(&gpu, &[], format, &placeholder, target);

    assert!(matches!(
        result,
        Err(GpuError::ChannelCount {
            name: "ingest_words",
            channels: 3
        })
    ));
}

#[test]
fn egress_of_an_empty_frame_still_rejects_three_channels() {
    let gpu = test_gpu_client();
    let frame = gpu.alloc(64).unwrap();
    let placeholder = gpu.alloc(4).unwrap();
    let source = GpuEgressSource {
        frame: &frame,
        pixels: 0,
        channels: 3,
        bias: 0.0,
    };

    let result = gpu_io::egress(&gpu, source, &[], SampleFormat::U8, &placeholder);

    assert!(matches!(
        result,
        Err(GpuError::ChannelCount {
            name: "egress_words",
            channels: 3
        })
    ));
}

#[test]
fn empty_frames_with_valid_channels_are_ok() {
    let gpu = test_gpu_client();
    let buffer = gpu.alloc(64).unwrap();
    let placeholder = gpu.alloc(4).unwrap();
    let target = GpuIngestTarget {
        ring: &buffer,
        offset: 0,
        pixels: 0,
        channels: 2,
        bias: 0.0,
    };
    let source = GpuEgressSource {
        frame: &buffer,
        pixels: 0,
        channels: 2,
        bias: 0.0,
    };

    let ingested = gpu_io::ingest(&gpu, &[], SampleFormat::U8, &placeholder, target);
    let egressed = gpu_io::egress(&gpu, source, &[], SampleFormat::U8, &placeholder);

    assert!(ingested.is_ok(), "{ingested:?}");
    assert!(egressed.is_ok(), "{egressed:?}");
}

#[test]
fn egress_u8_pins_nan_and_out_of_range_samples() {
    let client = test_gpu_client();
    if !is_bit_exact(client.api()) {
        eprintln!("skipped, NaN and inf are undefined under fast math");
        return;
    }

    let frame = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5, 1.5];

    let planes = run_egress_on_rust_gpu(&client, &frame, frame.len(), 1, SampleFormat::U8);

    assert_eq!(planes, [[0, 255, 0, 0, 255]]);
}

/// No tolerance on a bit-exact API, and [METAL_F32_TOLERANCE] otherwise.
fn f32_tolerance(api: GpuApi) -> f32 {
    if is_bit_exact(api) {
        return 0.0;
    }

    METAL_F32_TOLERANCE
}

fn assert_ingest_matches_oracle_on_rust_gpu(width: u32, height: u32, channels: u32, format: SampleFormat) {
    let client = test_gpu_client();
    let (actual, expected) = run_ingest_on_rust_gpu(&client, width, height, channels, format);

    if is_bit_exact(client.api()) {
        assert_close(&actual, &expected);
        return;
    }

    assert_within("ingest words", &expected, &actual, METAL_F32_TOLERANCE);
}

fn run_ingest_on_rust_gpu(
    client: &GpuClient,
    width: u32,
    height: u32,
    channels: u32,
    format: SampleFormat,
) -> (Vec<f32>, Vec<f32>) {
    let pixels = (width * height) as usize;
    let max = format.max_value();

    let channel_codes: Vec<Vec<u16>> = (0..channels as u16)
        .map(|channel| codes(pixels, channel, max as u16))
        .collect();
    let planes: Vec<GpuBuffer> = channel_codes
        .iter()
        .map(|codes| {
            let bytes = encode(codes, format);
            client.upload_read_only(&bytes).unwrap()
        })
        .collect();

    // Two slots, writing into the second, so the offset is exercised.
    let frame_len = pixels * channels as usize;
    let ring_values = vec![-1.0f32; frame_len * 2];
    let ring = client.upload(&ring_values).unwrap();
    let placeholder = client.alloc(4).unwrap();
    let target = GpuIngestTarget {
        ring: &ring,
        offset: frame_len as u32,
        pixels: pixels as u32,
        channels,
        bias: 0.0,
    };

    gpu_io::ingest(client, &planes, format, &placeholder, target).unwrap();

    let ring_values = client.read::<f32>(&ring).unwrap();
    let actual = ring_values[frame_len..].to_vec();

    let mut expected = vec![0.0f32; frame_len];
    for pixel in 0..pixels {
        for channel in 0..channels as usize {
            let code = channel_codes[channel][pixel];
            expected[pixel * channels as usize + channel] = code as f32 / max;
        }
    }

    (actual, expected)
}

#[test]
fn ingest_u8_luma_matches_the_host_oracle_on_rust_gpu() {
    assert_ingest_matches_oracle_on_rust_gpu(5, 3, 1, SampleFormat::U8);
}

#[test]
fn ingest_u8_odd_sized_chroma_matches_the_host_oracle_on_rust_gpu() {
    assert_ingest_matches_oracle_on_rust_gpu(3, 3, 2, SampleFormat::U8);
}

#[test]
fn ingest_u16_at_depth_16_matches_the_host_oracle_on_rust_gpu() {
    assert_ingest_matches_oracle_on_rust_gpu(4, 4, 1, SampleFormat::U16 { depth: 16 });
}

#[test]
fn ingest_u8_across_many_cubes_matches_the_host_oracle_on_rust_gpu() {
    assert_ingest_matches_oracle_on_rust_gpu(300, 3, 2, SampleFormat::U8);
}

#[test]
fn ingest_u16_across_many_cubes_matches_the_host_oracle_on_rust_gpu() {
    assert_ingest_matches_oracle_on_rust_gpu(300, 3, 2, SampleFormat::U16 { depth: 12 });
}

#[test]
fn ingest_u16_at_depth_16_across_many_cubes_matches_the_host_oracle_on_rust_gpu() {
    assert_ingest_matches_oracle_on_rust_gpu(300, 3, 1, SampleFormat::U16 { depth: 16 });
}

#[test]
fn ingest_f32_copies_samples_across_many_cubes_on_rust_gpu() {
    assert_f32_ingest_copies_on_rust_gpu(300, 3);
}

#[test]
fn ingest_f32_copies_samples_on_rust_gpu() {
    assert_f32_ingest_copies_on_rust_gpu(4, 3);
}

#[test]
fn ingest_f32_adds_the_bias_on_rust_gpu() {
    let width = 4;
    let height = 3;
    let pixels = (width * height) as usize;
    let channel_values: Vec<Vec<f32>> = (0..2)
        .map(|channel| {
            let mut values: Vec<f32> = (0..pixels)
                .map(|pixel| (pixel + channel * 100) as f32 * 0.01 - 0.5)
                .collect();
            values[..4].copy_from_slice(&[-0.6, 0.0, 0.5, 1.2]);

            values
        })
        .collect();

    let client = test_gpu_client();
    let actual = run_f32_ingest_on_rust_gpu(&client, &channel_values, width, height, 0.5);

    let mut expected = vec![0.0f32; pixels * 2];
    for pixel in 0..pixels {
        for channel in 0..2 {
            expected[pixel * 2 + channel] = channel_values[channel][pixel] + 0.5;
        }
    }

    let tolerance = f32_tolerance(client.api());
    assert_within("ingest f32 bias", &expected, &actual, tolerance);
}

fn assert_f32_ingest_copies_on_rust_gpu(width: u32, height: u32) {
    let pixels = (width * height) as usize;
    let channel_values: Vec<Vec<f32>> = (0..2)
        .map(|channel| {
            let mut values: Vec<f32> = (0..pixels)
                .map(|pixel| (pixel + channel * 100) as f32 * 0.001)
                .collect();
            values[..3].copy_from_slice(&[0.0, 1.0, 1.0 - f32::EPSILON]);

            values
        })
        .collect();

    let client = test_gpu_client();
    let actual = run_f32_ingest_on_rust_gpu(&client, &channel_values, width, height, 0.0);

    let mut expected = vec![0.0f32; pixels * 2];
    for pixel in 0..pixels {
        for channel in 0..2 {
            expected[pixel * 2 + channel] = channel_values[channel][pixel];
        }
    }

    let tolerance = f32_tolerance(client.api());
    assert_within("ingest f32 copy", &expected, &actual, tolerance);
}

/// Ingests two f32 planes into a single ring slot and returns the interleaved ring.
fn run_f32_ingest_on_rust_gpu(
    client: &GpuClient,
    channel_values: &[Vec<f32>],
    width: u32,
    height: u32,
    bias: f32,
) -> Vec<f32> {
    let pixels = (width * height) as usize;
    let planes: Vec<GpuBuffer> = channel_values
        .iter()
        .map(|values| client.upload_read_only(values).unwrap())
        .collect();
    let ring_values = vec![-1.0f32; pixels * 2];
    let ring = client.upload(&ring_values).unwrap();
    let placeholder = client.alloc(4).unwrap();
    let target = GpuIngestTarget {
        ring: &ring,
        offset: 0,
        pixels: pixels as u32,
        channels: 2,
        bias,
    };

    gpu_io::ingest(client, &planes, SampleFormat::F32, &placeholder, target).unwrap();

    client.read::<f32>(&ring).unwrap()
}

/// Runs `egress` and returns each plane's bytes up to its last pixel, ignoring the final word's padding.
fn run_egress_on_rust_gpu(
    client: &GpuClient,
    frame: &[f32],
    pixels: usize,
    channels: u32,
    format: SampleFormat,
) -> Vec<Vec<u8>> {
    let frame_buffer = client.upload(frame).unwrap();
    let plane_bytes = format.plane_bytes(pixels as u64) as usize;
    let sentinel = vec![0xAAu8; plane_bytes];
    let outputs: Vec<GpuBuffer> = (0..channels).map(|_| client.upload(&sentinel).unwrap()).collect();
    let placeholder = client.alloc(4).unwrap();
    let source = GpuEgressSource {
        frame: &frame_buffer,
        pixels: pixels as u32,
        channels,
        bias: 0.0,
    };

    gpu_io::egress(client, source, &outputs, format, &placeholder).unwrap();

    let length = pixels * bytes_per_sample(format);
    outputs
        .iter()
        .map(|output| {
            let bytes = client.read::<u8>(output).unwrap();
            bytes[..length].to_vec()
        })
        .collect()
}

fn assert_egress_matches_oracle_on_rust_gpu(width: u32, height: u32, channels: u32, format: SampleFormat) {
    let client = test_gpu_client();
    let pixels = (width * height) as usize;
    let frame = egress_frame(pixels, channels, format);
    let actual = run_egress_on_rust_gpu(&client, &frame, pixels, channels, format);
    let expected = quantise_planes(&frame, channels, format);

    if is_bit_exact(client.api()) {
        assert_eq!(actual, expected);
        return;
    }

    for (actual, expected) in actual.iter().zip(&expected) {
        let actual = byte_codes(actual, format);
        let expected = byte_codes(expected, format);
        assert_within("egress words", &expected, &actual, METAL_CODE_TOLERANCE);
    }
}

/// The sample codes of a plane's little-endian bytes, as f32.
fn byte_codes(bytes: &[u8], format: SampleFormat) -> Vec<f32> {
    let sample_bytes = bytes_per_sample(format);

    bytes
        .chunks_exact(sample_bytes)
        .map(|sample| {
            let high_byte = sample.get(1).copied().unwrap_or(0);
            let low = u32::from(sample[0]);
            let high = u32::from(high_byte);
            let code = low | (high << 8);
            code as f32
        })
        .collect()
}

#[test]
fn egress_u8_luma_matches_the_pack_oracle_on_rust_gpu() {
    assert_egress_matches_oracle_on_rust_gpu(5, 3, 1, SampleFormat::U8);
}

#[test]
fn egress_u8_odd_sized_chroma_matches_the_pack_oracle_on_rust_gpu() {
    assert_egress_matches_oracle_on_rust_gpu(3, 3, 2, SampleFormat::U8);
}

#[test]
fn egress_u16_at_depth_16_hits_the_top_code_on_rust_gpu() {
    assert_egress_matches_oracle_on_rust_gpu(4, 4, 1, SampleFormat::U16 { depth: 16 });
}

#[test]
fn egress_u8_across_many_cubes_matches_the_pack_oracle_on_rust_gpu() {
    assert_egress_matches_oracle_on_rust_gpu(300, 9, 2, SampleFormat::U8);
}

#[test]
fn egress_u8_luma_across_many_cubes_matches_the_pack_oracle_on_rust_gpu() {
    assert_egress_matches_oracle_on_rust_gpu(300, 9, 1, SampleFormat::U8);
}

#[test]
fn egress_u16_across_many_cubes_matches_the_pack_oracle_on_rust_gpu() {
    assert_egress_matches_oracle_on_rust_gpu(300, 9, 2, SampleFormat::U16 { depth: 10 });
}

#[test]
fn egress_u16_at_depth_16_across_many_cubes_matches_the_pack_oracle_on_rust_gpu() {
    assert_egress_matches_oracle_on_rust_gpu(300, 9, 2, SampleFormat::U16 { depth: 16 });
}

#[test]
fn egress_f32_writes_unclamped_samples_on_rust_gpu() {
    assert_f32_egress_copies_on_rust_gpu(3, 2, 2);
}

#[test]
fn egress_f32_across_many_cubes_copies_samples_on_rust_gpu() {
    assert_f32_egress_copies_on_rust_gpu(300, 9, 2);
}

#[test]
fn egress_f32_subtracts_the_bias_unclamped_on_rust_gpu() {
    let width = 4;
    let height = 3;
    let channels = 2;
    let pixels = (width * height) as usize;
    let mut frame: Vec<f32> = (0..pixels * channels as usize)
        .map(|index| index as f32 * 0.05 - 0.2)
        .collect();
    frame[..6].copy_from_slice(&[-0.2, 0.5, 1.7, 0.5, 1.7, -0.2]);

    let client = test_gpu_client();
    let actual = run_f32_egress_on_rust_gpu(&client, &frame, width, height, channels, 0.5);

    let tolerance = f32_tolerance(client.api());
    for (channel, values) in actual.iter().enumerate() {
        let expected: Vec<f32> = (0..pixels)
            .map(|pixel| frame[pixel * channels as usize + channel] - 0.5)
            .collect();
        assert_within("egress f32 bias", &expected, values, tolerance);
    }
}

fn assert_f32_egress_copies_on_rust_gpu(width: u32, height: u32, channels: u32) {
    let pixels = (width * height) as usize;
    let frame = egress_frame(pixels, channels, SampleFormat::F32);

    let client = test_gpu_client();
    let actual = run_f32_egress_on_rust_gpu(&client, &frame, width, height, channels, 0.0);

    let tolerance = f32_tolerance(client.api());
    for (channel, values) in actual.iter().enumerate() {
        let expected: Vec<f32> = (0..pixels)
            .map(|pixel| frame[pixel * channels as usize + channel])
            .collect();
        assert_within("egress f32 copy", &expected, values, tolerance);
    }
}

/// Egresses an interleaved frame into f32 planes and returns each plane.
fn run_f32_egress_on_rust_gpu(
    client: &GpuClient,
    frame: &[f32],
    width: u32,
    height: u32,
    channels: u32,
    bias: f32,
) -> Vec<Vec<f32>> {
    let pixels = (width * height) as usize;
    let frame_buffer = client.upload(frame).unwrap();
    let outputs: Vec<GpuBuffer> = (0..channels)
        .map(|_| client.alloc(pixels as u64 * 4).unwrap())
        .collect();
    let placeholder = client.alloc(4).unwrap();
    let source = GpuEgressSource {
        frame: &frame_buffer,
        pixels: pixels as u32,
        channels,
        bias,
    };

    gpu_io::egress(client, source, &outputs, SampleFormat::F32, &placeholder).unwrap();

    outputs
        .iter()
        .map(|output| client.read::<f32>(output).unwrap())
        .collect()
}
