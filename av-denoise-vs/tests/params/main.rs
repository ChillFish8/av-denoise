mod nl4d;
mod nlmeans;
mod wiener;

use av_denoise::{ChannelIntent, ChromaSiting, Depth, Subsampling};
use av_denoise_vs::params::{
    AlgorithmKind,
    RawFormat,
    RawParams,
    full_range_from_props,
    layout_from_format,
    plane_options_from,
};
use vapoursynth::format::{ColorFamily, SampleType};

fn test_format_yuv(subsampling_w: u8, subsampling_h: u8, bits_per_sample: u8) -> RawFormat {
    RawFormat {
        sample_type: SampleType::Integer,
        bits_per_sample,
        subsampling_w,
        subsampling_h,
        color_family: ColorFamily::YUV,
    }
}

fn test_format_rgb(bits_per_sample: u8) -> RawFormat {
    RawFormat {
        sample_type: SampleType::Integer,
        bits_per_sample,
        subsampling_w: 0,
        subsampling_h: 0,
        color_family: ColorFamily::RGB,
    }
}

fn test_format_yuv_float(subsampling_w: u8, subsampling_h: u8, bits_per_sample: u8) -> RawFormat {
    RawFormat {
        sample_type: SampleType::Float,
        bits_per_sample,
        subsampling_w,
        subsampling_h,
        color_family: ColorFamily::YUV,
    }
}

fn test_format_gray_float(bits_per_sample: u8) -> RawFormat {
    RawFormat {
        sample_type: SampleType::Float,
        bits_per_sample,
        subsampling_w: 0,
        subsampling_h: 0,
        color_family: ColorFamily::Gray,
    }
}

fn test_format_gray(bits_per_sample: u8) -> RawFormat {
    RawFormat {
        sample_type: SampleType::Integer,
        bits_per_sample,
        subsampling_w: 0,
        subsampling_h: 0,
        color_family: ColorFamily::Gray,
    }
}

#[test]
fn channel_mode_yuv_is_unknown() {
    let raw = RawParams {
        channel_mode: Some("yuv".to_string()),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nlmeans)
        .unwrap_err()
        .to_string();

    assert_eq!(
        err,
        "unknown channel_mode 'yuv', expected one of 'luma', 'chroma', 'luma,chroma'"
    );
}

#[test]
fn luma_comma_chroma_parses_to_luma_chroma() {
    let raw = RawParams {
        channel_mode: Some("luma,chroma".to_string()),
        ..RawParams::default()
    };
    let options = plane_options_from(&raw, AlgorithmKind::Nlmeans).unwrap();

    assert_eq!(options.intent, ChannelIntent::LumaChroma);
}

#[test]
fn chroma_comma_luma_parses_to_luma_chroma() {
    let raw = RawParams {
        channel_mode: Some("chroma,luma".to_string()),
        ..RawParams::default()
    };
    let options = plane_options_from(&raw, AlgorithmKind::Nlmeans).unwrap();

    assert_eq!(options.intent, ChannelIntent::LumaChroma);
}

#[test]
fn lumachroma_is_rejected() {
    let raw = RawParams {
        channel_mode: Some("lumachroma".to_string()),
        ..RawParams::default()
    };
    let err = plane_options_from(&raw, AlgorithmKind::Nlmeans)
        .unwrap_err()
        .to_string();

    assert_eq!(
        err,
        "unknown channel_mode 'lumachroma', expected one of 'luma', 'chroma', 'luma,chroma'"
    );
}

#[test]
fn accepts_the_three_supported_subsamplings_at_eight_bit() {
    let cases = [
        (test_format_yuv(1, 1, 8), Subsampling::Yuv420),
        (test_format_yuv(1, 0, 8), Subsampling::Yuv422),
        (test_format_yuv(0, 0, 8), Subsampling::Yuv444),
    ];
    for (format, expected) in cases {
        let layout = layout_from_format(format, 160, 120).unwrap();

        assert_eq!(layout.subsampling, expected);
        assert_eq!(layout.depth, Depth::Eight);
        assert_eq!(layout.chroma_siting, ChromaSiting::Unknown);
        assert!(!layout.full_range);
    }
}

#[test]
fn the_range_props_set_full_range() {
    assert!(full_range_from_props(Some(1), None));
    assert!(!full_range_from_props(Some(0), None));
    assert!(full_range_from_props(None, Some(0)));
    assert!(!full_range_from_props(None, Some(1)));
    assert!(!full_range_from_props(None, None));
}

#[test]
fn the_range_prop_wins_over_the_colour_range_prop() {
    assert!(full_range_from_props(Some(1), Some(1)));
    assert!(!full_range_from_props(Some(0), Some(0)));
}

#[test]
fn accepts_sixteen_bit_integer_yuv() {
    let layout = layout_from_format(test_format_yuv(1, 1, 16), 160, 120).unwrap();
    assert_eq!(layout.depth.bits(), 16);
    assert_eq!(layout.luma_bytes(), 38400);
    assert_eq!(layout.chroma_bytes(), 9600);
}

#[test]
fn rejects_rgb_with_a_clear_message() {
    let format = test_format_rgb(8);
    let err = layout_from_format(format, 160, 120).unwrap_err().to_string();

    assert!(err.to_lowercase().contains("rgb"), "got {err}");
    assert!(
        err.to_lowercase().contains("yuv"),
        "error should say what to convert to, got {err}"
    );
}

#[test]
fn accepts_32_bit_float_yuv() {
    let cases = [
        (test_format_yuv_float(0, 0, 32), Subsampling::Yuv444),
        (test_format_yuv_float(1, 0, 32), Subsampling::Yuv422),
        (test_format_yuv_float(1, 1, 32), Subsampling::Yuv420),
    ];
    for (format, expected) in cases {
        let layout = layout_from_format(format, 160, 120).unwrap();

        assert_eq!(layout.subsampling, expected);
        assert_eq!(layout.depth, Depth::Float);
    }
}

#[test]
fn rejects_half_float_with_a_message_naming_32_bit() {
    let format = test_format_yuv_float(1, 1, 16);
    let err = layout_from_format(format, 160, 120).unwrap_err().to_string();

    assert!(err.contains("32-bit float"), "got {err}");
}

#[test]
fn rejects_gray_float_with_the_gray_message() {
    let format = test_format_gray_float(32);
    let err = layout_from_format(format, 160, 120).unwrap_err().to_string();

    assert!(err.to_lowercase().contains("gray"), "got {err}");
}

#[test]
fn rejects_gray_with_a_clear_message() {
    let format = test_format_gray(8);
    let err = layout_from_format(format, 160, 120).unwrap_err().to_string();

    assert!(err.to_lowercase().contains("gray"), "got {err}");
    assert!(
        err.to_lowercase().contains("yuv"),
        "error should say what is accepted, got {err}"
    );
}
