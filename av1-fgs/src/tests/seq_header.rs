use crate::bitstream::BitWriter;
use crate::error::Av1FgsError;
use crate::seq_header::{SequenceHeader, Subsampling};

#[derive(Clone, Copy)]
struct SeqConfig {
    profile: u8,
    reduced_still: bool,
    width: u32,
    height: u32,
    high_bitdepth: bool,
    twelve_bit: bool,
    mono_chrome: bool,
    srgb_identity: bool,
    color_range: bool,
    subsampling_x: bool,
    subsampling_y: bool,
    film_grain_present: bool,
}

fn build_seq_payload(cfg: SeqConfig) -> (Vec<u8>, usize) {
    let mut writer = BitWriter::new();
    writer.write_bits(u32::from(cfg.profile), 3);
    writer.write_bool(cfg.reduced_still); // still_picture
    writer.write_bool(cfg.reduced_still); // reduced_still_picture_header

    if cfg.reduced_still {
        writer.write_bits(8, 5); // seq_level_idx[0]
    } else {
        writer.write_bool(false); // timing_info_present_flag
        writer.write_bool(false); // initial_display_delay_present_flag
        writer.write_bits(0, 5); // operating_points_cnt_minus_1 = 0
        writer.write_bits(0, 12); // operating_point_idc[0]
        writer.write_bits(8, 5); // seq_level_idx[0] (>7 -> tier follows)
        writer.write_bool(false); // seq_tier[0]
    }

    // 12-bit max width / height
    writer.write_bits(11, 4); // frame_width_bits_minus_1
    writer.write_bits(11, 4); // frame_height_bits_minus_1
    writer.write_bits(cfg.width - 1, 12);
    writer.write_bits(cfg.height - 1, 12);

    if !cfg.reduced_still {
        writer.write_bool(false); // frame_id_numbers_present_flag
    }

    writer.write_bool(true); // use_128x128_superblock
    writer.write_bool(true); // enable_filter_intra
    writer.write_bool(true); // enable_intra_edge_filter

    if !cfg.reduced_still {
        writer.write_bool(true); // enable_interintra_compound
        writer.write_bool(true); // enable_masked_compound
        writer.write_bool(true); // enable_warped_motion
        writer.write_bool(true); // enable_dual_filter
        writer.write_bool(true); // enable_order_hint
        writer.write_bool(true); // enable_jnt_comp
        writer.write_bool(true); // enable_ref_frame_mvs
        writer.write_bool(true); // seq_choose_screen_content_tools
        writer.write_bool(true); // seq_choose_integer_mv
        writer.write_bits(6, 3); // order_hint_bits_minus_1 -> 7 bits
    }

    writer.write_bool(false); // enable_superres
    writer.write_bool(true); // enable_cdef
    writer.write_bool(true); // enable_restoration

    // color_config()
    writer.write_bool(cfg.high_bitdepth);
    if cfg.profile == 2 && cfg.high_bitdepth {
        writer.write_bool(cfg.twelve_bit);
    }

    if cfg.profile != 1 {
        writer.write_bool(cfg.mono_chrome);
    }

    if cfg.srgb_identity {
        writer.write_bool(true); // color_description_present_flag
        writer.write_bits(1, 8); // CP_BT_709
        writer.write_bits(13, 8); // TC_SRGB
        writer.write_bits(0, 8); // MC_IDENTITY
    } else {
        writer.write_bool(false); // color_description_present_flag
    }

    if cfg.mono_chrome {
        writer.write_bool(cfg.color_range);
    } else if !cfg.srgb_identity {
        writer.write_bool(cfg.color_range);
        if cfg.profile == 2 && cfg.high_bitdepth && cfg.twelve_bit {
            writer.write_bool(cfg.subsampling_x);
            if cfg.subsampling_x {
                writer.write_bool(cfg.subsampling_y);
            }
        }
        let eff_sub_x = match cfg.profile {
            0 => true,
            1 => false,
            _ if cfg.high_bitdepth && cfg.twelve_bit => cfg.subsampling_x,
            _ => true,
        };

        let eff_sub_y = match cfg.profile {
            0 => true,
            1 => false,
            _ if cfg.high_bitdepth && cfg.twelve_bit => cfg.subsampling_x && cfg.subsampling_y,
            _ => false,
        };

        if eff_sub_x && eff_sub_y {
            writer.write_bits(0, 2); // chroma_sample_position
        }

        writer.write_bool(false); // separate_uv_delta_q
    } else {
        // sRGB identity still has separate_uv_delta_q
        writer.write_bool(false);
    }

    let fg_bit = writer.bit_len();
    writer.write_bool(cfg.film_grain_present);
    writer.write_trailing_bits();
    (writer.into_bytes(), fg_bit)
}

#[test]
fn parse_sequence_header_profiles_and_bit_depths() {
    let cases = [
        // Profile 0: 8-bit 4:2:0
        (
            SeqConfig {
                profile: 0,
                reduced_still: false,
                width: 1920,
                height: 1080,
                high_bitdepth: false,
                twelve_bit: false,
                mono_chrome: false,
                srgb_identity: false,
                color_range: false,
                subsampling_x: true,
                subsampling_y: true,
                film_grain_present: false,
            },
            8u8,
            Subsampling::Yuv420,
            false,
        ),
        // Profile 0: 10-bit 4:2:0
        (
            SeqConfig {
                profile: 0,
                reduced_still: false,
                width: 3840,
                height: 2160,
                high_bitdepth: true,
                twelve_bit: false,
                mono_chrome: false,
                srgb_identity: false,
                color_range: false,
                subsampling_x: true,
                subsampling_y: true,
                film_grain_present: true,
            },
            10,
            Subsampling::Yuv420,
            false,
        ),
        // Profile 0: 8-bit 4:0:0 monochrome
        (
            SeqConfig {
                profile: 0,
                reduced_still: false,
                width: 640,
                height: 480,
                high_bitdepth: false,
                twelve_bit: false,
                mono_chrome: true,
                srgb_identity: false,
                color_range: true,
                subsampling_x: true,
                subsampling_y: true,
                film_grain_present: false,
            },
            8,
            Subsampling::Yuv400,
            true,
        ),
        // Profile 1: 8-bit 4:4:4
        (
            SeqConfig {
                profile: 1,
                reduced_still: false,
                width: 1280,
                height: 720,
                high_bitdepth: false,
                twelve_bit: false,
                mono_chrome: false,
                srgb_identity: false,
                color_range: false,
                subsampling_x: false,
                subsampling_y: false,
                film_grain_present: false,
            },
            8,
            Subsampling::Yuv444,
            false,
        ),
        // Profile 2: 12-bit 4:2:2
        (
            SeqConfig {
                profile: 2,
                reduced_still: false,
                width: 1920,
                height: 1080,
                high_bitdepth: true,
                twelve_bit: true,
                mono_chrome: false,
                srgb_identity: false,
                color_range: false,
                subsampling_x: true,
                subsampling_y: false,
                film_grain_present: false,
            },
            12,
            Subsampling::Yuv422,
            false,
        ),
        // Profile 2: 12-bit 4:2:0
        (
            SeqConfig {
                profile: 2,
                reduced_still: false,
                width: 1920,
                height: 1080,
                high_bitdepth: true,
                twelve_bit: true,
                mono_chrome: false,
                srgb_identity: false,
                color_range: false,
                subsampling_x: true,
                subsampling_y: true,
                film_grain_present: false,
            },
            12,
            Subsampling::Yuv420,
            false,
        ),
        // Profile 2: 12-bit 4:4:4 + reduced_still_picture_header
        (
            SeqConfig {
                profile: 2,
                reduced_still: true,
                width: 1024,
                height: 768,
                high_bitdepth: true,
                twelve_bit: true,
                mono_chrome: false,
                srgb_identity: false,
                color_range: true,
                subsampling_x: false,
                subsampling_y: false,
                film_grain_present: true,
            },
            12,
            Subsampling::Yuv444,
            false,
        ),
    ];

    for (idx, (cfg, expected_depth, expected_sub, expected_mono)) in cases.into_iter().enumerate() {
        let (payload, expected_fg_bit) = build_seq_payload(cfg);
        let parsed = SequenceHeader::parse(&payload).expect("SequenceHeader::parse");
        let info = parsed.info();
        assert_eq!(info.seq_profile, cfg.profile, "case {idx} profile");
        assert_eq!(info.bit_depth, expected_depth, "case {idx} bit_depth");
        assert_eq!(info.subsampling, expected_sub, "case {idx} subsampling");
        assert_eq!(info.mono_chrome, expected_mono, "case {idx} mono_chrome");
        assert_eq!(info.color_range, cfg.color_range, "case {idx} color_range");
        assert_eq!(info.max_width, cfg.width, "case {idx} width");
        assert_eq!(info.max_height, cfg.height, "case {idx} height");
        assert_eq!(
            info.film_grain_params_present, cfg.film_grain_present,
            "case {idx} film_grain_params_present"
        );
        assert_eq!(parsed.fg_flag_bit, expected_fg_bit, "case {idx} fg_flag_bit");
    }
}

#[test]
fn color_config_srgb_identity_branch_sets_full_range_and_444() {
    let cfg = SeqConfig {
        profile: 1,
        reduced_still: false,
        width: 1920,
        height: 1080,
        high_bitdepth: false,
        twelve_bit: false,
        mono_chrome: false,
        srgb_identity: true,
        color_range: false, // uncoded in sRGB identity branch, must become true
        subsampling_x: true,
        subsampling_y: true,
        film_grain_present: false,
    };
    let (payload, fg_bit) = build_seq_payload(cfg);
    let parsed = SequenceHeader::parse(&payload).expect("parse srgb identity seq");
    let info = parsed.info();
    assert!(
        info.color_range,
        "sRGB identity branch must force color_range = true"
    );
    assert_eq!(info.subsampling, Subsampling::Yuv444);
    assert_eq!(parsed.fg_flag_bit, fg_bit);
}

#[test]
fn patch_film_grain_present_flips_exactly_one_bit_in_place() {
    let cfg = SeqConfig {
        profile: 0,
        reduced_still: false,
        width: 1920,
        height: 1080,
        high_bitdepth: true,
        twelve_bit: false,
        mono_chrome: false,
        srgb_identity: false,
        color_range: false,
        subsampling_x: true,
        subsampling_y: true,
        film_grain_present: false,
    };
    let (payload, fg_bit) = build_seq_payload(cfg);
    let parsed = SequenceHeader::parse(&payload).expect("parse");
    let patched = parsed.patch_film_grain_present(&payload);

    assert_eq!(
        patched.len(),
        payload.len(),
        "patching must not change payload length"
    );
    let xor_bits: u32 = payload
        .iter()
        .zip(patched.iter())
        .map(|(&a, &b)| (a ^ b).count_ones())
        .sum();
    assert_eq!(xor_bits, 1, "patching must flip exactly one bit");
    let byte_idx = fg_bit / 8;
    let bit_mask = 1u8 << (7 - (fg_bit % 8));
    assert_eq!(payload[byte_idx] ^ patched[byte_idx], bit_mask);

    let reparsed = SequenceHeader::parse(&patched).expect("reparse patched");
    assert!(reparsed.info().film_grain_params_present);
    let mut expected_info = parsed.info();
    expected_info.film_grain_params_present = true;
    assert_eq!(reparsed.info(), expected_info);
}

#[test]
fn check_compatible_rejects_midstream_dims_depth_subsampling_or_range_change() {
    let base = SeqConfig {
        profile: 2,
        reduced_still: false,
        width: 1920,
        height: 1080,
        high_bitdepth: true,
        twelve_bit: true,
        mono_chrome: false,
        srgb_identity: false,
        color_range: false,
        subsampling_x: true,
        subsampling_y: true,
        film_grain_present: false,
    };
    let base_hdr = SequenceHeader::parse(&build_seq_payload(base).0).expect("base");
    assert!(base_hdr.check_compatible(&base_hdr).is_ok());

    let mut diff_dims = base;
    diff_dims.width = 1280;
    let hdr = SequenceHeader::parse(&build_seq_payload(diff_dims).0).expect("dims");
    assert!(matches!(
        base_hdr.check_compatible(&hdr),
        Err(Av1FgsError::UnsupportedSequenceChange(_))
    ));

    let mut diff_depth = base;
    diff_depth.twelve_bit = false;
    let hdr = SequenceHeader::parse(&build_seq_payload(diff_depth).0).expect("depth");
    assert!(matches!(
        base_hdr.check_compatible(&hdr),
        Err(Av1FgsError::UnsupportedSequenceChange(_))
    ));

    let mut diff_sub = base;
    diff_sub.subsampling_y = false;
    let hdr = SequenceHeader::parse(&build_seq_payload(diff_sub).0).expect("sub");
    assert!(matches!(
        base_hdr.check_compatible(&hdr),
        Err(Av1FgsError::UnsupportedSequenceChange(_))
    ));

    let mut diff_range = base;
    diff_range.color_range = true;
    let hdr = SequenceHeader::parse(&build_seq_payload(diff_range).0).expect("range");
    assert!(matches!(
        base_hdr.check_compatible(&hdr),
        Err(Av1FgsError::UnsupportedSequenceChange(_))
    ));
}
