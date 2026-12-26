use av_denoise::{ChromaSiting, Depth, Subsampling};

/// Maps an FFmpeg chroma location onto a siting.
///
/// Locations that have no y4m tag, such as top or bottom, are [ChromaSiting::Unknown].
pub fn siting_from_chroma_location(location: i32) -> ChromaSiting {
    match location {
        1 => ChromaSiting::Left,
        2 => ChromaSiting::Center,
        3 => ChromaSiting::TopLeft,
        _ => ChromaSiting::Unknown,
    }
}

/// Reads the siting a 4:2:0 y4m colourspace tag declares.
pub fn siting_from_y4m(colorspace: y4m::Colorspace) -> ChromaSiting {
    match colorspace {
        y4m::Colorspace::C420mpeg2 => ChromaSiting::Left,
        y4m::Colorspace::C420jpeg => ChromaSiting::Center,
        y4m::Colorspace::C420paldv => ChromaSiting::TopLeft,
        _ => ChromaSiting::Unknown,
    }
}

/// Error text for a float depth, which y4m cannot carry.
pub const FLOAT_UNSUPPORTED: &str = "y4m has no float format, the CLI supports 8, 10 and 12-bit sources";
pub const SIXTEEN_UNSUPPORTED: &str = "the CLI supports only 8, 10 and 12-bit Y4M output, not 16-bit";

/// Maps a [Subsampling], [Depth] and [ChromaSiting] onto the matching [y4m::Colorspace].
///
/// Only 8-bit 4:2:0 carries a siting, because ffmpeg ignores every siting tag on high bit depth y4m.
/// The CLI does not write float or 16-bit Y4M.
pub fn subsampling_to_y4m(
    subsampling: Subsampling,
    depth: Depth,
    siting: ChromaSiting,
) -> Result<y4m::Colorspace, anyhow::Error> {
    if depth == Depth::Float {
        anyhow::bail!(FLOAT_UNSUPPORTED);
    }

    if depth == Depth::Sixteen {
        anyhow::bail!(SIXTEEN_UNSUPPORTED);
    }

    let colorspace = match (subsampling, depth) {
        (Subsampling::Yuv420, Depth::Eight) => yuv420_eight_colorspace(siting),
        (Subsampling::Yuv420, Depth::Ten) => y4m::Colorspace::C420p10,
        (Subsampling::Yuv420, Depth::Twelve) => y4m::Colorspace::C420p12,
        (Subsampling::Yuv422, Depth::Eight) => y4m::Colorspace::C422,
        (Subsampling::Yuv422, Depth::Ten) => y4m::Colorspace::C422p10,
        (Subsampling::Yuv422, Depth::Twelve) => y4m::Colorspace::C422p12,
        (Subsampling::Yuv444, Depth::Eight) => y4m::Colorspace::C444,
        (Subsampling::Yuv444, Depth::Ten) => y4m::Colorspace::C444p10,
        (Subsampling::Yuv444, Depth::Twelve) => y4m::Colorspace::C444p12,
        (_, Depth::Float | Depth::Sixteen) => unreachable!("checked above"),
    };

    Ok(colorspace)
}

fn yuv420_eight_colorspace(siting: ChromaSiting) -> y4m::Colorspace {
    match siting {
        ChromaSiting::Left => y4m::Colorspace::C420mpeg2,
        ChromaSiting::Center => y4m::Colorspace::C420jpeg,
        ChromaSiting::TopLeft => y4m::Colorspace::C420paldv,
        ChromaSiting::Unknown => y4m::Colorspace::C420,
    }
}

/// Maps a [y4m::Colorspace] back onto a [Subsampling] and [Depth].
///
/// Grayscale and other unsupported colorspaces are rejected with an error naming what is required.
pub fn subsampling_from_y4m(colorspace: y4m::Colorspace) -> Result<(Subsampling, Depth), anyhow::Error> {
    let subsampling = match colorspace {
        y4m::Colorspace::C420
        | y4m::Colorspace::C420jpeg
        | y4m::Colorspace::C420paldv
        | y4m::Colorspace::C420mpeg2
        | y4m::Colorspace::C420p10
        | y4m::Colorspace::C420p12 => Subsampling::Yuv420,
        y4m::Colorspace::C422 | y4m::Colorspace::C422p10 | y4m::Colorspace::C422p12 => Subsampling::Yuv422,
        y4m::Colorspace::C444 | y4m::Colorspace::C444p10 | y4m::Colorspace::C444p12 => Subsampling::Yuv444,
        other => anyhow::bail!("unsupported y4m colorspace {other:?}, need 4:2:0, 4:2:2, or 4:4:4"),
    };

    let bit_depth = colorspace.get_bit_depth();
    let depth = Depth::from_bits(bit_depth)?;

    Ok((subsampling, depth))
}

/// Pulls the `X`-prefixed vendor extension params, such as `XCOLORRANGE=LIMITED`, out of a y4m header.
///
/// The leading `X` is stripped because [y4m::EncoderBuilder::append_vendor_extension] adds it back.
/// A token that [y4m::VendorExtensionString] rejects, one containing a space, is skipped rather
/// than failing the run.
pub fn y4m_vendor_extensions(raw_params: &[u8]) -> Vec<y4m::VendorExtensionString> {
    raw_params
        .split(|&byte| byte == b' ')
        .filter(|token| token.first() == Some(&b'X'))
        .filter_map(|token| {
            let value = token[1..].to_vec();
            y4m::VendorExtensionString::new(value).ok()
        })
        .collect()
}

#[cfg(test)]
mod colorspace_tests {
    use super::*;

    #[test]
    fn colorspace_round_trips_every_supported_combination() {
        let combos = [
            (Subsampling::Yuv420, Depth::Eight),
            (Subsampling::Yuv420, Depth::Ten),
            (Subsampling::Yuv420, Depth::Twelve),
            (Subsampling::Yuv422, Depth::Eight),
            (Subsampling::Yuv422, Depth::Ten),
            (Subsampling::Yuv422, Depth::Twelve),
            (Subsampling::Yuv444, Depth::Eight),
            (Subsampling::Yuv444, Depth::Ten),
            (Subsampling::Yuv444, Depth::Twelve),
        ];

        for (subsampling, depth) in combos {
            let colorspace = subsampling_to_y4m(subsampling, depth, ChromaSiting::Unknown).unwrap();
            let (mapped_subsampling, mapped_depth) =
                subsampling_from_y4m(colorspace).expect("should map back");

            assert_eq!(
                mapped_subsampling, subsampling,
                "subsampling lost for {colorspace:?}"
            );
            assert_eq!(mapped_depth, depth, "depth lost for {colorspace:?}");
        }
    }

    #[test]
    fn float_depth_has_no_y4m_colorspace() {
        let result = subsampling_to_y4m(Subsampling::Yuv420, Depth::Float, ChromaSiting::Unknown);
        let err = result.expect_err("float should be rejected");

        assert_eq!(err.to_string(), FLOAT_UNSUPPORTED);
    }

    #[test]
    fn ten_bit_420_maps_to_c420p10() {
        let colorspace = subsampling_to_y4m(Subsampling::Yuv420, Depth::Ten, ChromaSiting::Unknown).unwrap();

        // `y4m::Colorspace` does not derive `PartialEq`, so `assert_eq!` won't compile here.
        assert!(matches!(colorspace, y4m::Colorspace::C420p10));
    }

    #[test]
    fn eight_bit_420_variants_all_map_to_yuv420_eight() {
        for colorspace in [
            y4m::Colorspace::C420,
            y4m::Colorspace::C420jpeg,
            y4m::Colorspace::C420paldv,
            y4m::Colorspace::C420mpeg2,
        ] {
            let (subsampling, depth) = subsampling_from_y4m(colorspace).expect("should map");

            assert_eq!(subsampling, Subsampling::Yuv420);
            assert_eq!(depth, Depth::Eight);
        }
    }

    #[test]
    fn grayscale_colorspaces_are_rejected_with_a_clear_message() {
        for colorspace in [y4m::Colorspace::Cmono, y4m::Colorspace::Cmono12] {
            let err = subsampling_from_y4m(colorspace).expect_err("grayscale should be rejected");
            let message = err.to_string();
            let colorspace_name = format!("{colorspace:?}");

            assert!(
                message.contains(&colorspace_name),
                "error should name the offending colorspace, got {message}"
            );
        }
    }

    #[test]
    fn eight_bit_420_maps_each_siting_to_its_y4m_tag() {
        let left = subsampling_to_y4m(Subsampling::Yuv420, Depth::Eight, ChromaSiting::Left).unwrap();
        let center = subsampling_to_y4m(Subsampling::Yuv420, Depth::Eight, ChromaSiting::Center).unwrap();
        let top_left = subsampling_to_y4m(Subsampling::Yuv420, Depth::Eight, ChromaSiting::TopLeft).unwrap();

        assert!(matches!(left, y4m::Colorspace::C420mpeg2));
        assert!(matches!(center, y4m::Colorspace::C420jpeg));
        assert!(matches!(top_left, y4m::Colorspace::C420paldv));
    }

    #[test]
    fn unknown_siting_keeps_plain_c420() {
        let colorspace =
            subsampling_to_y4m(Subsampling::Yuv420, Depth::Eight, ChromaSiting::Unknown).unwrap();

        assert!(matches!(colorspace, y4m::Colorspace::C420));
    }

    #[test]
    fn non_420_and_high_bit_depth_keep_todays_tags() {
        let sitings = [ChromaSiting::Left, ChromaSiting::Center, ChromaSiting::TopLeft];

        for siting in sitings {
            let ten_bit = subsampling_to_y4m(Subsampling::Yuv420, Depth::Ten, siting).unwrap();
            let twelve_bit = subsampling_to_y4m(Subsampling::Yuv420, Depth::Twelve, siting).unwrap();
            let yuv422 = subsampling_to_y4m(Subsampling::Yuv422, Depth::Eight, siting).unwrap();
            let yuv444 = subsampling_to_y4m(Subsampling::Yuv444, Depth::Eight, siting).unwrap();

            assert!(matches!(ten_bit, y4m::Colorspace::C420p10));
            assert!(matches!(twelve_bit, y4m::Colorspace::C420p12));
            assert!(matches!(yuv422, y4m::Colorspace::C422));
            assert!(matches!(yuv444, y4m::Colorspace::C444));
        }
    }

    #[test]
    fn siting_round_trips_through_the_y4m_tag() {
        let sitings = [
            ChromaSiting::Left,
            ChromaSiting::Center,
            ChromaSiting::TopLeft,
            ChromaSiting::Unknown,
        ];

        for siting in sitings {
            let colorspace = subsampling_to_y4m(Subsampling::Yuv420, Depth::Eight, siting).unwrap();

            assert_eq!(siting_from_y4m(colorspace), siting);
        }
    }

    #[test]
    fn chroma_locations_map_to_sitings() {
        assert_eq!(siting_from_chroma_location(1), ChromaSiting::Left);
        assert_eq!(siting_from_chroma_location(2), ChromaSiting::Center);
        assert_eq!(siting_from_chroma_location(3), ChromaSiting::TopLeft);
        assert_eq!(siting_from_chroma_location(0), ChromaSiting::Unknown);
        assert_eq!(siting_from_chroma_location(4), ChromaSiting::Unknown);
        assert_eq!(siting_from_chroma_location(6), ChromaSiting::Unknown);
    }
}
