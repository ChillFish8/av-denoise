use super::records::hashed_unit;
use crate::engine::{ChromaLayout, ChromaSiting, Geometry, SampleFormat};
use crate::noise::colour::COLOUR_MEAN_FIELDS;
use crate::noise::temporal::temporal_stats_blocks;

/// Reads both grids' block means of a frame of 8-bit `codes` uploaded in the geometry's format,
/// on one backend.
pub(crate) type MeansRunner = fn(Geometry, &[Vec<u32>; 3]) -> [Vec<f32>; 2];

fn assert_close(actual: f32, expected: f32, tolerance: f32, what: &str) {
    let gap = (actual - expected).abs();
    assert!(gap <= tolerance, "{what}: {actual} against {expected}");
}

/// Packs `codes` into the word layout of `format`.
///
/// A `centred` float plane holds chroma, which sits between -0.5 and 0.5. The bytes pad with zeroes
/// to whole words.
pub(crate) fn pack(codes: &[u32], format: SampleFormat, centred: bool) -> Vec<u8> {
    let float_bias = if centred { 0.5 } else { 0.0 };

    let mut bytes: Vec<u8> = match format {
        SampleFormat::U8 => codes.iter().map(|&code| code as u8).collect(),
        SampleFormat::U16 { .. } => codes
            .iter()
            .flat_map(|&code| (code as u16).to_le_bytes())
            .collect(),
        SampleFormat::F32 => codes
            .iter()
            .flat_map(|&code| (code as f32 / 255.0 - float_bias).to_le_bytes())
            .collect(),
    };

    let words = bytes.len().div_ceil(size_of::<u32>());
    bytes.resize(words * size_of::<u32>(), 0);

    bytes
}

/// The 8-bit codes of a test frame's planes, luma then Cb then Cr.
pub(crate) fn colour_planes(width: u32, height: u32, chroma_width: u32, chroma_height: u32) -> [Vec<u32>; 3] {
    let luma = (0..width * height)
        .map(|index| 30 + (hashed_unit(1, index) * 170.0) as u32)
        .collect();
    let cb = (0..chroma_width * chroma_height)
        .map(|index| 16 + (hashed_unit(2, index) * 224.0) as u32)
        .collect();
    let cr = (0..chroma_width * chroma_height)
        .map(|index| 16 + (hashed_unit(3, index) * 224.0) as u32)
        .collect();

    [luma, cb, cr]
}

/// The mean of `plane` over the rectangle between `left`, `top` and `right`, `bottom`.
fn rectangle_mean(plane: &[u32], stride: u32, left: u32, top: u32, right: u32, bottom: u32) -> f32 {
    let mut sum = 0u64;
    for y in top..bottom {
        for x in left..right {
            sum += u64::from(plane[(y * stride + x) as usize]);
        }
    }

    let pixels = (right - left) * (bottom - top);
    sum as f32 / pixels as f32
}

/// The 4:2:0 8-bit geometry of the high bit depth test's frame.
fn deep_test_geometry() -> Geometry {
    Geometry {
        width: 72,
        height: 40,
        chroma: ChromaLayout::Yuv420,
        input: SampleFormat::U8,
        output: SampleFormat::U8,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

pub(crate) fn check_high_bit_depth_maps_to_the_same_means(measure: MeansRunner) {
    let base = deep_test_geometry();
    let width = base.width;
    let height = base.height;
    let (chroma_width, chroma_height) = base.plane_dims(1);
    let codes = colour_planes(width, height, chroma_width, chroma_height);
    let eight_bit = measure(base, &codes);

    // The luma grid's first block covers chroma pixels 0..8, and the chroma grid's last column
    // covers luma pixels 64..72.
    let luma_block = [
        rectangle_mean(&codes[0], width, 0, 0, 16, 16),
        rectangle_mean(&codes[1], chroma_width, 0, 0, 8, 8) - 128.0,
        rectangle_mean(&codes[2], chroma_width, 0, 0, 8, 8) - 128.0,
    ];
    let chroma_block = [
        rectangle_mean(&codes[0], width, 64, 0, 72, 32),
        rectangle_mean(&codes[1], chroma_width, 32, 0, 36, 16) - 128.0,
        rectangle_mean(&codes[2], chroma_width, 32, 0, 36, 16) - 128.0,
    ];
    let (chroma_blocks_x, _) = temporal_stats_blocks(chroma_width, chroma_height);
    let last_column = ((chroma_blocks_x - 1) * COLOUR_MEAN_FIELDS) as usize;
    for field in 0..3 {
        assert_close(eight_bit[0][field], luma_block[field], 1.0e-3, "luma grid mean");
        assert_close(
            eight_bit[1][last_column + field],
            chroma_block[field],
            1.0e-3,
            "chroma grid mean",
        );
    }

    for depth in [10u8, 12] {
        let shift = u32::from(depth) - 8;
        let deep_codes = codes
            .clone()
            .map(|plane| plane.iter().map(|&code| code << shift).collect());
        let format = SampleFormat::U16 { depth };
        let geometry = Geometry {
            input: format,
            ..base
        };
        let deep = measure(geometry, &deep_codes);

        assert_eq!(deep, eight_bit, "{depth}-bit means");
    }

    let float = Geometry {
        input: SampleFormat::F32,
        ..base
    };
    let float_means = measure(float, &codes);
    for (grid, (measured, expected)) in float_means.iter().zip(&eight_bit).enumerate() {
        for (index, (value, reference)) in measured.iter().zip(expected).enumerate() {
            assert_close(
                *value,
                *reference,
                1.0e-3,
                &format!("float grid {grid} value {index}"),
            );
        }
    }
}
