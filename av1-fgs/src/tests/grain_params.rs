use crate::bitstream::{BitReader, BitWriter};
use crate::grain_params::{
    ChromaGrainParams,
    FilmGrainParams,
    parse_film_grain_params,
    write_film_grain_params,
};
use crate::seq_header::SequenceHeader;

fn test_seq(mono_chrome: bool, color_range: bool) -> SequenceHeader {
    let mut writer = BitWriter::new();
    writer.write_bits(0, 3); // profile 0
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false); // timing_info_present_flag
    writer.write_bool(false); // initial_display_delay_present_flag
    writer.write_bits(0, 5); // operating_points_cnt_minus_1
    writer.write_bits(0, 12);
    writer.write_bits(8, 5);
    writer.write_bool(false);
    writer.write_bits(11, 4);
    writer.write_bits(11, 4);
    writer.write_bits(1919, 12);
    writer.write_bits(1079, 12);
    writer.write_bool(false); // frame_id_numbers_present_flag
    writer.write_bool(true);
    writer.write_bool(true);
    writer.write_bool(true);
    writer.write_bool(true);
    writer.write_bool(true);
    writer.write_bool(true);
    writer.write_bool(true);
    writer.write_bool(true);
    writer.write_bool(true);
    writer.write_bool(true);
    writer.write_bool(true);
    writer.write_bool(true);
    writer.write_bits(6, 3);
    writer.write_bool(false);
    writer.write_bool(true);
    writer.write_bool(true);
    // color_config
    writer.write_bool(false); // 8-bit
    writer.write_bool(mono_chrome);
    writer.write_bool(false); // color_description_present_flag
    writer.write_bool(color_range);
    if !mono_chrome {
        writer.write_bits(0, 2); // chroma_sample_position
        writer.write_bool(false); // separate_uv_delta_q
    }
    writer.write_bool(true); // film_grain_params_present
    writer.write_trailing_bits();
    SequenceHeader::parse(&writer.into_bytes()).expect("valid test sequence header")
}

fn sample_params(grain_scale_shift: u8, ar_shift: u8, scaling_shift: u8) -> FilmGrainParams {
    FilmGrainParams {
        seed: 0x4A2B,
        ar_shift,
        scaling_shift,
        grain_scale_shift,
        luma_points: [(0, 10), (64, 20), (128, 30), (192, 25), (255, 15)],
        luma_ar_coeffs: [
            1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16, 17, -18, 19, -20, 21, -22, 23, -24,
        ],
        chroma: Some(ChromaGrainParams {
            cb_points: [(0, 4), (64, 8), (128, 12), (192, 8), (255, 4)],
            cr_points: [(0, 5), (64, 9), (128, 13), (192, 9), (255, 5)],
            cb_ar_coeffs: [2; 24],
            cr_ar_coeffs: [-3; 24],
        }),
    }
}

#[test]
fn apply_grain_zero_writes_single_zero_bit() {
    let seq = test_seq(false, false);

    let mut w_none = BitWriter::new();
    write_film_grain_params(&mut w_none, None, &seq, true);
    assert_eq!(w_none.bit_len(), 1, "None must write 1 bit (apply_grain=0)");
    let bytes = w_none.into_bytes();
    let mut reader = BitReader::new(&bytes);
    let parsed = parse_film_grain_params(&mut reader, &seq, true).expect("parse None");
    assert!(parsed.is_none());
    assert_eq!(reader.bit_pos(), 1);

    let zero_params = FilmGrainParams {
        seed: 123,
        ar_shift: 7,
        scaling_shift: 9,
        grain_scale_shift: 0,
        luma_points: [(0, 0), (64, 0), (128, 0), (192, 0), (255, 0)],
        luma_ar_coeffs: [0; 24],
        chroma: Some(ChromaGrainParams {
            cb_points: [(0, 0), (64, 0), (128, 0), (192, 0), (255, 0)],
            cr_points: [(0, 0), (64, 0), (128, 0), (192, 0), (255, 0)],
            cb_ar_coeffs: [0; 24],
            cr_ar_coeffs: [0; 24],
        }),
    };
    assert!(zero_params.is_zero(), "all-zero luma+chroma must report is_zero");
    let mut w_zero = BitWriter::new();
    write_film_grain_params(&mut w_zero, Some(&zero_params), &seq, false);
    assert_eq!(w_zero.bit_len(), 1, "all-zero params must write 1 bit");
}

#[test]
fn roundtrip_luma_and_chroma_including_grain_scale_shift() {
    for grain_scale_shift in 0..=3u8 {
        for &(ar_shift, scaling_shift, is_inter, color_range) in &[
            (6u8, 8u8, false, false),
            (7, 9, true, true),
            (8, 10, true, false),
            (9, 11, false, true),
        ] {
            let seq = test_seq(false, color_range);
            let params = sample_params(grain_scale_shift, ar_shift, scaling_shift);

            let mut writer = BitWriter::new();
            write_film_grain_params(&mut writer, Some(&params), &seq, is_inter);
            let written_bits = writer.bit_len();
            let bytes = writer.into_bytes();

            let mut reader = BitReader::new(&bytes);
            let summary = parse_film_grain_params(&mut reader, &seq, is_inter)
                .expect("parse written grain params")
                .expect("apply_grain should be true");
            assert_eq!(
                reader.bit_pos(),
                written_bits,
                "reader must consume exact written bits"
            );
            assert_eq!(summary.seed, params.seed);
            assert!(summary.update_grain);
            assert_eq!(summary.num_y_points, 5);
            assert_eq!(summary.num_cb_points, 5);
            assert_eq!(summary.num_cr_points, 5);
            assert_eq!(summary.grain_scale_shift, grain_scale_shift);
            assert_eq!(summary.ar_shift, ar_shift);
            assert_eq!(summary.scaling_shift, scaling_shift);
            assert_eq!(summary.clip_to_restricted_range, !color_range);
        }
    }
}

#[test]
fn parse_existing_update_grain_zero_reads_three_bit_ref_idx() {
    let seq = test_seq(false, false);
    let mut writer = BitWriter::new();
    writer.write_bool(true); // apply_grain = 1
    writer.write_bits(0x1234, 16); // grain_seed
    writer.write_bool(false); // update_grain = 0
    writer.write_bits(5, 3); // film_grain_params_ref_idx = 5
    writer.write_bits(0xFF, 8); // trailing garbage must not be consumed
    let bytes = writer.into_bytes();

    let mut reader = BitReader::new(&bytes);
    let summary = parse_film_grain_params(&mut reader, &seq, true)
        .expect("parse update_grain=0")
        .expect("apply_grain=1");
    assert_eq!(
        reader.bit_pos(),
        1 + 16 + 1 + 3,
        "must stop right after 3-bit ref_idx"
    );
    assert_eq!(summary.seed, 0x1234);
    assert!(!summary.update_grain);
}

#[test]
fn parse_chroma_scaling_from_luma_and_ar_lag_variants() {
    let seq = test_seq(false, false);
    for ar_lag in 0..=3u32 {
        for &(num_y_points, chroma_from_luma) in &[(0u32, true), (3, true), (0, false), (2, false)] {
            let mut writer = BitWriter::new();
            writer.write_bool(true); // apply_grain
            writer.write_bits(0x0042, 16); // seed
            writer.write_bool(true); // update_grain (inter)
            writer.write_bits(num_y_points, 4);
            for i in 0..num_y_points {
                writer.write_bits(i * 40, 8);
                writer.write_bits(16, 8);
            }
            writer.write_bool(chroma_from_luma);
            let (num_cb, num_cr) = if chroma_from_luma || num_y_points == 0 {
                (0u32, 0u32)
            } else {
                writer.write_bits(2, 4);
                for _ in 0..2 {
                    writer.write_bits(0, 8);
                    writer.write_bits(8, 8);
                }
                writer.write_bits(1, 4);
                writer.write_bits(0, 8);
                writer.write_bits(8, 8);
                (2, 1)
            };
            writer.write_bits(1, 2); // grain_scaling_minus_8
            writer.write_bits(ar_lag, 2);
            let num_pos_luma = 2 * ar_lag * (ar_lag + 1);
            let num_pos_chroma = if num_y_points > 0 {
                for _ in 0..num_pos_luma {
                    writer.write_bits(128, 8);
                }

                num_pos_luma + 1
            } else {
                num_pos_luma
            };

            if chroma_from_luma || num_cb > 0 {
                for _ in 0..num_pos_chroma {
                    writer.write_bits(128, 8);
                }
            }

            if chroma_from_luma || num_cr > 0 {
                for _ in 0..num_pos_chroma {
                    writer.write_bits(128, 8);
                }
            }
            writer.write_bits(1, 2); // ar_coeff_shift_minus_6
            writer.write_bits(2, 2); // grain_scale_shift
            if num_cb > 0 {
                writer.write_bits(128, 8);
                writer.write_bits(192, 8);
                writer.write_bits(256, 9);
            }

            if num_cr > 0 {
                writer.write_bits(128, 8);
                writer.write_bits(192, 8);
                writer.write_bits(256, 9);
            }
            writer.write_bool(true); // overlap_flag
            writer.write_bool(true); // clip_to_restricted_range

            let expected_bits = writer.bit_len();
            let bytes = writer.into_bytes();
            let mut reader = BitReader::new(&bytes);
            let summary = parse_film_grain_params(&mut reader, &seq, true)
                .expect("parse variant")
                .expect("apply_grain=1");
            assert_eq!(
                reader.bit_pos(),
                expected_bits,
                "bit count mismatch for ar_lag={ar_lag}, num_y={num_y_points}, cfl={chroma_from_luma}"
            );
            assert_eq!(summary.grain_scale_shift, 2);
        }
    }
}

#[test]
fn zero_luma_with_active_chroma_on_420_keeps_five_y_points() {
    let seq = test_seq(false, false);
    let params = FilmGrainParams {
        seed: 0x7777,
        ar_shift: 7,
        scaling_shift: 9,
        grain_scale_shift: 1,
        luma_points: [(0, 0), (64, 0), (128, 0), (192, 0), (255, 0)],
        luma_ar_coeffs: [0; 24],
        chroma: Some(ChromaGrainParams {
            cb_points: [(0, 6), (64, 10), (128, 12), (192, 10), (255, 6)],
            cr_points: [(0, 5), (64, 9), (128, 11), (192, 9), (255, 5)],
            cb_ar_coeffs: [1; 24],
            cr_ar_coeffs: [-1; 24],
        }),
    };
    assert!(
        !params.is_zero(),
        "zero luma with active chroma must NOT be considered zero"
    );

    let mut writer = BitWriter::new();
    write_film_grain_params(&mut writer, Some(&params), &seq, true);
    let expected_bits = writer.bit_len();
    let bytes = writer.into_bytes();

    let mut reader = BitReader::new(&bytes);
    let summary = parse_film_grain_params(&mut reader, &seq, true)
        .expect("parse 4:2:0 zero-luma active-chroma")
        .expect("apply_grain must be 1");
    assert_eq!(reader.bit_pos(), expected_bits);
    assert_eq!(
        summary.num_y_points, 5,
        "4:2:0 active chroma must emit num_y_points = 5 per AV1 §5.9.30"
    );
    assert_eq!(summary.num_cb_points, 5);
    assert_eq!(summary.num_cr_points, 5);
    assert_eq!(summary.cb_mult, Some(128));
    assert_eq!(summary.cb_luma_mult, Some(192));
    assert_eq!(summary.cb_offset, Some(256));
}

#[test]
fn monochrome_omits_chroma_syntax_elements() {
    let seq = test_seq(true, true);
    let params = sample_params(0, 7, 9);

    let mut writer = BitWriter::new();
    write_film_grain_params(&mut writer, Some(&params), &seq, false);
    let expected_bits = writer.bit_len();
    let bytes = writer.into_bytes();

    let mut reader = BitReader::new(&bytes);
    let summary = parse_film_grain_params(&mut reader, &seq, false)
        .expect("parse monochrome grain params")
        .expect("apply_grain=1");
    assert_eq!(reader.bit_pos(), expected_bits);
    assert_eq!(summary.num_y_points, 5);
    assert_eq!(summary.num_cb_points, 0);
    assert_eq!(summary.num_cr_points, 0);
    assert_eq!(summary.cb_mult, None);
    assert!(!summary.clip_to_restricted_range);
}
