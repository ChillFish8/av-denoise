use crate::bitstream::{BitReader, BitWriter};
use crate::grain_params::{
    ChromaGrainParams,
    FilmGrainParams,
    ParsedFullGrain,
    num_pos_luma,
    parse_film_grain_params,
    parse_film_grain_params_full,
    write_film_grain_params,
};
use crate::seq_header::SequenceHeader;

fn test_seq_subsampling(
    seq_profile: u32,
    mono_chrome: bool,
    subsampling_x: bool,
    subsampling_y: bool,
    color_range: bool,
) -> SequenceHeader {
    let mut writer = BitWriter::new();
    writer.write_bits(seq_profile, 3);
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
    if seq_profile != 1 {
        writer.write_bool(mono_chrome);
    }
    writer.write_bool(false); // color_description_present_flag
    writer.write_bool(color_range);
    if !mono_chrome {
        if seq_profile == 2 {
            writer.write_bool(subsampling_x);
            writer.write_bool(subsampling_y);
        }

        if subsampling_x && subsampling_y {
            writer.write_bits(0, 2); // chroma_sample_position
        }
        writer.write_bool(false); // separate_uv_delta_q
    }
    writer.write_bool(true); // film_grain_params_present
    writer.write_trailing_bits();
    SequenceHeader::parse(&writer.into_bytes()).expect("valid test sequence header")
}

fn test_seq(mono_chrome: bool, color_range: bool) -> SequenceHeader {
    test_seq_subsampling(0, mono_chrome, true, true, color_range)
}

fn sample_params(grain_scale_shift: u8, ar_shift: u8, scaling_shift: u8) -> FilmGrainParams {
    FilmGrainParams {
        seed: 0x4A2B,
        ar_coeff_lag: 3,
        ar_shift,
        scaling_shift,
        grain_scale_shift,
        overlap_flag: true,
        luma_points: vec![(0, 10), (64, 20), (128, 30), (192, 25), (255, 15)],
        luma_ar_coeffs: vec![
            1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16, 17, -18, 19, -20, 21, -22, 23, -24,
        ],
        chroma: Some(ChromaGrainParams {
            chroma_scaling_from_luma: false,
            cb_points: vec![(0, 4), (64, 8), (128, 12), (192, 8), (255, 4)],
            cr_points: vec![(0, 5), (64, 9), (128, 13), (192, 9), (255, 5)],
            cb_ar_coeffs: vec![2; 25],
            cr_ar_coeffs: vec![-3; 25],
            cb_mult: ChromaGrainParams::DEFAULT_MULT,
            cb_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cb_offset: ChromaGrainParams::DEFAULT_OFFSET,
            cr_mult: ChromaGrainParams::DEFAULT_MULT,
            cr_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cr_offset: ChromaGrainParams::DEFAULT_OFFSET,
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
        ar_coeff_lag: 3,
        ar_shift: 7,
        scaling_shift: 9,
        grain_scale_shift: 0,
        overlap_flag: true,
        luma_points: vec![(0, 0), (64, 0), (128, 0), (192, 0), (255, 0)],
        luma_ar_coeffs: vec![0; 24],
        chroma: Some(ChromaGrainParams {
            chroma_scaling_from_luma: false,
            cb_points: vec![(0, 0), (64, 0), (128, 0), (192, 0), (255, 0)],
            cr_points: vec![(0, 0), (64, 0), (128, 0), (192, 0), (255, 0)],
            cb_ar_coeffs: vec![0; 25],
            cr_ar_coeffs: vec![0; 25],
            cb_mult: ChromaGrainParams::DEFAULT_MULT,
            cb_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cb_offset: ChromaGrainParams::DEFAULT_OFFSET,
            cr_mult: ChromaGrainParams::DEFAULT_MULT,
            cr_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cr_offset: ChromaGrainParams::DEFAULT_OFFSET,
        }),
    };
    assert!(zero_params.is_zero(), "all-zero luma+chroma must report is_zero");
    let mut w_zero = BitWriter::new();
    write_film_grain_params(&mut w_zero, Some(&zero_params), &seq, false);
    assert_eq!(w_zero.bit_len(), 1, "all-zero params must write 1 bit");
}

#[test]
fn cfl_with_zero_luma_is_zero_and_writes_single_zero_bit() {
    let seq = test_seq(false, false);
    let params = FilmGrainParams {
        seed: 99,
        ar_coeff_lag: 1,
        ar_shift: 7,
        scaling_shift: 9,
        grain_scale_shift: 0,
        overlap_flag: true,
        luma_points: vec![(0, 0), (255, 0)],
        luma_ar_coeffs: vec![0; 4],
        chroma: Some(ChromaGrainParams {
            chroma_scaling_from_luma: true,
            cb_points: Vec::new(),
            cr_points: Vec::new(),
            cb_ar_coeffs: vec![1; 5],
            cr_ar_coeffs: vec![-1; 5],
            cb_mult: ChromaGrainParams::DEFAULT_MULT,
            cb_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cb_offset: ChromaGrainParams::DEFAULT_OFFSET,
            cr_mult: ChromaGrainParams::DEFAULT_MULT,
            cr_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cr_offset: ChromaGrainParams::DEFAULT_OFFSET,
        }),
    };

    assert!(params.is_zero(), "cfl with zero luma must report is_zero");
    assert!(params.is_zero_for_sequence(&seq.info()));

    let mut writer = BitWriter::new();
    write_film_grain_params(&mut writer, Some(&params), &seq, true);
    assert_eq!(writer.bit_len(), 1, "cfl zero luma must emit apply_grain=0");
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
            assert_eq!(summary.ar_coeff_lag, 3);
            assert!(!summary.chroma_scaling_from_luma);
            assert!(summary.overlap_flag);
            assert_eq!(summary.num_y_points, 5);
            assert_eq!(summary.num_cb_points, 5);
            assert_eq!(summary.num_cr_points, 5);
            assert_eq!(summary.grain_scale_shift, grain_scale_shift);
            assert_eq!(summary.ar_shift, ar_shift);
            assert_eq!(summary.scaling_shift, scaling_shift);
            assert_eq!(summary.cr_mult, Some(128));
            assert_eq!(summary.cr_luma_mult, Some(192));
            assert_eq!(summary.cr_offset, Some(256));
            assert_eq!(summary.clip_to_restricted_range, !color_range);

            let mut full_reader = BitReader::new(&bytes);
            let full = parse_film_grain_params_full(&mut full_reader, &seq, is_inter)
                .expect("parse_film_grain_params_full");
            assert_eq!(full_reader.bit_pos(), written_bits);
            assert_eq!(full, ParsedFullGrain::Full(params));
        }
    }
}

#[test]
fn full_roundtrip_across_ar_lags_variable_points_cfl_overlap_and_custom_chroma() {
    let seq = test_seq(false, false);

    for lag in 0..=3u8 {
        let pos_luma = num_pos_luma(lag);
        let pos_chroma = pos_luma + 1;
        let luma_points: Vec<(u8, u8)> = (0..(usize::from(lag) * 3 + 2))
            .map(|i| ((i * 20) as u8, (10 + i * 5) as u8))
            .collect();
        let luma_ar: Vec<i8> = (0..pos_luma).map(|i| (i as i8) - 10).collect();

        for &(cfl, overlap_flag) in &[(false, false), (false, true), (true, false), (true, true)] {
            let chroma = if cfl {
                ChromaGrainParams {
                    chroma_scaling_from_luma: true,
                    cb_points: Vec::new(),
                    cr_points: Vec::new(),
                    cb_ar_coeffs: (0..pos_chroma).map(|i| (i as i8) - 5).collect(),
                    cr_ar_coeffs: (0..pos_chroma).map(|i| 5 - (i as i8)).collect(),
                    cb_mult: ChromaGrainParams::DEFAULT_MULT,
                    cb_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
                    cb_offset: ChromaGrainParams::DEFAULT_OFFSET,
                    cr_mult: ChromaGrainParams::DEFAULT_MULT,
                    cr_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
                    cr_offset: ChromaGrainParams::DEFAULT_OFFSET,
                }
            } else {
                ChromaGrainParams {
                    chroma_scaling_from_luma: false,
                    cb_points: vec![(0, 12), (128, 24), (255, 8)],
                    cr_points: vec![(0, 6), (80, 18), (160, 22), (255, 10)],
                    cb_ar_coeffs: (0..pos_chroma).map(|i| (i as i8) - 12).collect(),
                    cr_ar_coeffs: (0..pos_chroma).map(|i| 12 - (i as i8)).collect(),
                    cb_mult: 140,
                    cb_luma_mult: 180,
                    cb_offset: 240,
                    cr_mult: 132,
                    cr_luma_mult: 200,
                    cr_offset: 300,
                }
            };

            let params = FilmGrainParams {
                seed: 1000 + u16::from(lag),
                ar_coeff_lag: lag,
                ar_shift: 6 + (lag % 4),
                scaling_shift: 8 + (lag % 4),
                grain_scale_shift: lag,
                overlap_flag,
                luma_points: luma_points.clone(),
                luma_ar_coeffs: luma_ar.clone(),
                chroma: Some(chroma),
            };

            let mut writer = BitWriter::new();
            write_film_grain_params(&mut writer, Some(&params), &seq, true);
            let written_bits = writer.bit_len();
            let bytes = writer.into_bytes();

            let mut reader = BitReader::new(&bytes);
            let parsed =
                parse_film_grain_params_full(&mut reader, &seq, true).expect("parse full generalized params");
            assert_eq!(reader.bit_pos(), written_bits);
            assert_eq!(
                parsed,
                ParsedFullGrain::Full(params),
                "roundtrip mismatch for lag={lag}, cfl={cfl}, overlap={overlap_flag}"
            );
        }
    }
}

#[test]
fn cb_only_and_cr_only_roundtrip_independently() {
    // 4:4:4 permits single-plane chroma grain without a dummy peer curve (unlike 4:2:0).
    let seq = test_seq_subsampling(1, false, false, false, false);

    let cb_only = FilmGrainParams {
        seed: 0x1111,
        ar_coeff_lag: 2,
        ar_shift: 7,
        scaling_shift: 9,
        grain_scale_shift: 1,
        overlap_flag: false,
        luma_points: vec![(0, 15), (255, 15)],
        luma_ar_coeffs: vec![1; 12],
        chroma: Some(ChromaGrainParams {
            chroma_scaling_from_luma: false,
            cb_points: vec![(0, 10), (255, 20)],
            cr_points: Vec::new(),
            cb_ar_coeffs: vec![3; 13],
            cr_ar_coeffs: Vec::new(),
            cb_mult: 150,
            cb_luma_mult: 170,
            cb_offset: 280,
            cr_mult: ChromaGrainParams::DEFAULT_MULT,
            cr_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cr_offset: ChromaGrainParams::DEFAULT_OFFSET,
        }),
    };

    let mut writer = BitWriter::new();
    write_film_grain_params(&mut writer, Some(&cb_only), &seq, false);
    let bytes = writer.into_bytes();
    let mut reader = BitReader::new(&bytes);
    let parsed = parse_film_grain_params_full(&mut reader, &seq, false).expect("cb_only parse");
    assert_eq!(parsed, ParsedFullGrain::Full(cb_only));

    let cr_only = FilmGrainParams {
        seed: 0x2222,
        ar_coeff_lag: 1,
        ar_shift: 8,
        scaling_shift: 10,
        grain_scale_shift: 2,
        overlap_flag: true,
        luma_points: vec![(0, 12), (128, 24), (255, 12)],
        luma_ar_coeffs: vec![-2; 4],
        chroma: Some(ChromaGrainParams {
            chroma_scaling_from_luma: false,
            cb_points: Vec::new(),
            cr_points: vec![(0, 9), (255, 18)],
            cb_ar_coeffs: Vec::new(),
            cr_ar_coeffs: vec![-4; 5],
            cb_mult: ChromaGrainParams::DEFAULT_MULT,
            cb_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cb_offset: ChromaGrainParams::DEFAULT_OFFSET,
            cr_mult: 110,
            cr_luma_mult: 210,
            cr_offset: 310,
        }),
    };

    let mut writer = BitWriter::new();
    write_film_grain_params(&mut writer, Some(&cr_only), &seq, true);
    let bytes = writer.into_bytes();
    let mut reader = BitReader::new(&bytes);
    let parsed = parse_film_grain_params_full(&mut reader, &seq, true).expect("cr_only parse");
    assert_eq!(parsed, ParsedFullGrain::Full(cr_only));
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

    let mut full_reader = BitReader::new(&bytes);
    let full = parse_film_grain_params_full(&mut full_reader, &seq, true).expect("parse full ref");
    assert_eq!(
        full,
        ParsedFullGrain::Ref {
            seed: 0x1234,
            ref_idx: 5,
        }
    );
    assert_eq!(full_reader.bit_pos(), 1 + 16 + 1 + 3);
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
                for i in 0..2u32 {
                    writer.write_bits(i * 100, 8);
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
            assert_eq!(summary.ar_coeff_lag, ar_lag as u8);
            assert_eq!(summary.chroma_scaling_from_luma, chroma_from_luma);
        }
    }
}

#[test]
fn zero_luma_with_active_chroma_on_420_preserves_explicit_y_points_and_auto_inserts_when_empty() {
    let seq_420 = test_seq(false, false);

    // Explicit 5-point zero luma curve is preserved.
    let explicit_params = FilmGrainParams {
        seed: 0x7777,
        ar_coeff_lag: 3,
        ar_shift: 7,
        scaling_shift: 9,
        grain_scale_shift: 1,
        overlap_flag: true,
        luma_points: vec![(0, 0), (64, 0), (128, 0), (192, 0), (255, 0)],
        luma_ar_coeffs: vec![0; 24],
        chroma: Some(ChromaGrainParams {
            chroma_scaling_from_luma: false,
            cb_points: vec![(0, 6), (64, 10), (128, 12), (192, 10), (255, 6)],
            cr_points: vec![(0, 5), (64, 9), (128, 11), (192, 9), (255, 5)],
            cb_ar_coeffs: vec![1; 25],
            cr_ar_coeffs: vec![-1; 25],
            cb_mult: ChromaGrainParams::DEFAULT_MULT,
            cb_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cb_offset: ChromaGrainParams::DEFAULT_OFFSET,
            cr_mult: ChromaGrainParams::DEFAULT_MULT,
            cr_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cr_offset: ChromaGrainParams::DEFAULT_OFFSET,
        }),
    };
    assert!(
        !explicit_params.is_zero(),
        "zero luma with active chroma must NOT be considered zero"
    );

    let mut writer = BitWriter::new();
    write_film_grain_params(&mut writer, Some(&explicit_params), &seq_420, true);
    let expected_bits = writer.bit_len();
    let bytes = writer.into_bytes();

    let mut reader = BitReader::new(&bytes);
    let summary = parse_film_grain_params(&mut reader, &seq_420, true)
        .expect("parse 4:2:0 zero-luma active-chroma")
        .expect("apply_grain must be 1");
    assert_eq!(reader.bit_pos(), expected_bits);
    assert_eq!(summary.num_y_points, 5);
    assert_eq!(summary.num_cb_points, 5);
    assert_eq!(summary.num_cr_points, 5);

    // Empty luma_points on 4:2:0 auto-inserts [(0, 0), (255, 0)] + zero luma AR + forced 0 cross-coeff.
    let empty_y_params = FilmGrainParams {
        seed: 0x8888,
        ar_coeff_lag: 1,
        ar_shift: 7,
        scaling_shift: 9,
        grain_scale_shift: 0,
        overlap_flag: true,
        luma_points: Vec::new(),
        luma_ar_coeffs: Vec::new(),
        chroma: Some(ChromaGrainParams {
            chroma_scaling_from_luma: false,
            cb_points: vec![(0, 12), (255, 12)],
            cr_points: vec![(0, 14), (255, 14)],
            cb_ar_coeffs: vec![2, -2, 3, -3],
            cr_ar_coeffs: vec![4, -4, 5, -5],
            cb_mult: ChromaGrainParams::DEFAULT_MULT,
            cb_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cb_offset: ChromaGrainParams::DEFAULT_OFFSET,
            cr_mult: ChromaGrainParams::DEFAULT_MULT,
            cr_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cr_offset: ChromaGrainParams::DEFAULT_OFFSET,
        }),
    };

    let mut w_empty = BitWriter::new();
    write_film_grain_params(&mut w_empty, Some(&empty_y_params), &seq_420, false);
    let bytes_empty = w_empty.into_bytes();

    let mut r_empty = BitReader::new(&bytes_empty);
    let ParsedFullGrain::Full(parsed) =
        parse_film_grain_params_full(&mut r_empty, &seq_420, false).expect("parse 4:2:0 dummy Y")
    else {
        panic!("expected ParsedFullGrain::Full");
    };
    assert_eq!(parsed.luma_points, vec![(0, 0), (255, 0)]);
    assert_eq!(parsed.luma_ar_coeffs, vec![0; 4]);
    let chroma = parsed.chroma.expect("active chroma");
    assert_eq!(chroma.cb_ar_coeffs, vec![2, -2, 3, -3, 0]);
    assert_eq!(chroma.cr_ar_coeffs, vec![4, -4, 5, -5, 0]);
}

#[test]
fn zero_luma_active_chroma_on_422_and_444_emits_num_y_points_zero() {
    let seq_422 = test_seq_subsampling(2, false, true, false, false);
    let seq_444 = test_seq_subsampling(1, false, false, false, false);

    let params = FilmGrainParams {
        seed: 0x9999,
        ar_coeff_lag: 1,
        ar_shift: 7,
        scaling_shift: 9,
        grain_scale_shift: 0,
        overlap_flag: true,
        luma_points: Vec::new(),
        luma_ar_coeffs: Vec::new(),
        chroma: Some(ChromaGrainParams {
            chroma_scaling_from_luma: false,
            cb_points: vec![(0, 12), (255, 12)],
            cr_points: vec![(0, 14), (255, 14)],
            cb_ar_coeffs: vec![2, -2, 3, -3],
            cr_ar_coeffs: vec![4, -4, 5, -5],
            cb_mult: 130,
            cb_luma_mult: 190,
            cb_offset: 250,
            cr_mult: 135,
            cr_luma_mult: 195,
            cr_offset: 260,
        }),
    };

    for (label, seq) in [("4:2:2", &seq_422), ("4:4:4", &seq_444)] {
        let mut writer = BitWriter::new();
        write_film_grain_params(&mut writer, Some(&params), seq, true);
        let bytes = writer.into_bytes();

        let mut reader = BitReader::new(&bytes);
        let parsed = parse_film_grain_params_full(&mut reader, seq, true)
            .expect("parse 4:2:2/4:4:4 empty luma active chroma");
        assert_eq!(
            parsed,
            ParsedFullGrain::Full(params.clone()),
            "{label} must emit num_y_points = 0 without dummy luma curve"
        );
    }
}

#[test]
fn monochrome_omits_chroma_syntax_elements_and_zero_luma_emits_apply_grain_zero() {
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
    assert_eq!(summary.cr_mult, None);
    assert!(!summary.clip_to_restricted_range);

    // Zero luma + active chroma on 4:0:0 monochrome must emit apply_grain = 0 (1 bit).
    let chroma_only = FilmGrainParams {
        seed: 0x3333,
        ar_coeff_lag: 0,
        ar_shift: 7,
        scaling_shift: 9,
        grain_scale_shift: 0,
        overlap_flag: true,
        luma_points: Vec::new(),
        luma_ar_coeffs: Vec::new(),
        chroma: params.chroma,
    };
    assert!(chroma_only.is_zero_for_sequence(&seq.info()));

    let mut w_mono = BitWriter::new();
    write_film_grain_params(&mut w_mono, Some(&chroma_only), &seq, true);
    assert_eq!(
        w_mono.bit_len(),
        1,
        "4:0:0 with zero luma must emit apply_grain = 0"
    );
}

#[test]
fn single_active_chroma_plane_on_420_synthesizes_zero_dummy_for_peer_plane() {
    let seq = test_seq(false, false);
    let active_points = vec![(0, 20), (255, 20)];
    let all_zero_points = vec![(0, 0), (64, 0), (128, 0), (192, 0), (255, 0)];
    let active_ar = vec![3, -2, 1, -1, 4];

    let cases = [
        ("cb active, cr empty", active_points.clone(), Vec::new(), true),
        (
            "cb active, cr all-zero",
            active_points.clone(),
            all_zero_points.clone(),
            true,
        ),
        ("cr active, cb empty", Vec::new(), active_points.clone(), false),
        (
            "cr active, cb all-zero",
            all_zero_points,
            active_points.clone(),
            false,
        ),
    ];

    for (label, cb_points, cr_points, cb_is_active) in cases {
        let params = FilmGrainParams {
            seed: 1234,
            ar_coeff_lag: 1,
            ar_shift: 7,
            scaling_shift: 9,
            grain_scale_shift: 0,
            overlap_flag: true,
            luma_points: vec![(0, 20), (255, 20)],
            luma_ar_coeffs: vec![1, -1, 2, -2],
            chroma: Some(ChromaGrainParams {
                chroma_scaling_from_luma: false,
                cb_points,
                cr_points,
                cb_ar_coeffs: if cb_is_active {
                    active_ar.clone()
                } else {
                    Vec::new()
                },
                cr_ar_coeffs: if cb_is_active {
                    Vec::new()
                } else {
                    active_ar.clone()
                },
                cb_mult: 140,
                cb_luma_mult: 180,
                cb_offset: 240,
                cr_mult: 132,
                cr_luma_mult: 200,
                cr_offset: 264,
            }),
        };

        let mut writer = BitWriter::new();
        write_film_grain_params(&mut writer, Some(&params), &seq, true);
        let bytes = writer.into_bytes();

        let mut reader = BitReader::new(&bytes);
        let ParsedFullGrain::Full(parsed) =
            parse_film_grain_params_full(&mut reader, &seq, true).expect("parse 4:2:0 single-chroma params")
        else {
            panic!("{label}: expected Full grain params");
        };

        let chroma = parsed.chroma.expect("chroma must be present");
        let dummy = vec![(0, 0), (255, 0)];
        let zero_ar = vec![0i8; 5];

        if cb_is_active {
            assert_eq!(chroma.cb_points, active_points, "{label}: cb_points");
            assert_eq!(chroma.cb_ar_coeffs, active_ar, "{label}: cb_ar_coeffs");
            assert_eq!(chroma.cb_mult, 140, "{label}: cb_mult");
            assert_eq!(chroma.cr_points, dummy, "{label}: cr dummy points");
            assert_eq!(chroma.cr_ar_coeffs, zero_ar, "{label}: cr zero AR coeffs");
            assert_eq!(
                chroma.cr_mult,
                ChromaGrainParams::DEFAULT_MULT,
                "{label}: cr_mult"
            );
            assert_eq!(
                chroma.cr_luma_mult,
                ChromaGrainParams::DEFAULT_LUMA_MULT,
                "{label}: cr_luma_mult"
            );
            assert_eq!(
                chroma.cr_offset,
                ChromaGrainParams::DEFAULT_OFFSET,
                "{label}: cr_offset"
            );
        } else {
            assert_eq!(chroma.cr_points, active_points, "{label}: cr_points");
            assert_eq!(chroma.cr_ar_coeffs, active_ar, "{label}: cr_ar_coeffs");
            assert_eq!(chroma.cr_mult, 132, "{label}: cr_mult");
            assert_eq!(chroma.cb_points, dummy, "{label}: cb dummy points");
            assert_eq!(chroma.cb_ar_coeffs, zero_ar, "{label}: cb zero AR coeffs");
            assert_eq!(
                chroma.cb_mult,
                ChromaGrainParams::DEFAULT_MULT,
                "{label}: cb_mult"
            );
            assert_eq!(
                chroma.cb_luma_mult,
                ChromaGrainParams::DEFAULT_LUMA_MULT,
                "{label}: cb_luma_mult"
            );
            assert_eq!(
                chroma.cb_offset,
                ChromaGrainParams::DEFAULT_OFFSET,
                "{label}: cb_offset"
            );
        }
    }
}

#[test]
fn single_active_chroma_plane_on_422_and_444_keeps_inactive_plane_empty() {
    let seq_422 = test_seq_subsampling(2, false, true, false, false);
    let seq_444 = test_seq_subsampling(1, false, false, false, false);

    let params = FilmGrainParams {
        seed: 1234,
        ar_coeff_lag: 0,
        ar_shift: 7,
        scaling_shift: 9,
        grain_scale_shift: 0,
        overlap_flag: true,
        luma_points: vec![(0, 20), (255, 20)],
        luma_ar_coeffs: Vec::new(),
        chroma: Some(ChromaGrainParams {
            chroma_scaling_from_luma: false,
            cb_points: vec![(0, 20), (255, 20)],
            cr_points: Vec::new(),
            cb_ar_coeffs: vec![0],
            cr_ar_coeffs: Vec::new(),
            cb_mult: ChromaGrainParams::DEFAULT_MULT,
            cb_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cb_offset: ChromaGrainParams::DEFAULT_OFFSET,
            cr_mult: ChromaGrainParams::DEFAULT_MULT,
            cr_luma_mult: ChromaGrainParams::DEFAULT_LUMA_MULT,
            cr_offset: ChromaGrainParams::DEFAULT_OFFSET,
        }),
    };

    for (label, seq) in [("4:2:2", &seq_422), ("4:4:4", &seq_444)] {
        let mut writer = BitWriter::new();
        write_film_grain_params(&mut writer, Some(&params), seq, true);
        let bytes = writer.into_bytes();

        let mut reader = BitReader::new(&bytes);
        let ParsedFullGrain::Full(parsed) =
            parse_film_grain_params_full(&mut reader, seq, true).expect("parse 4:2:2/4:4:4 single-chroma")
        else {
            panic!("{label}: expected Full grain params");
        };

        let chroma = parsed.chroma.expect("chroma present");
        assert_eq!(chroma.cb_points, vec![(0, 20), (255, 20)], "{label}");
        assert!(
            chroma.cr_points.is_empty(),
            "{label} must keep inactive cr_points empty"
        );
    }
}
