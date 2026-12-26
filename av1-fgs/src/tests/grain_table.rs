use std::io::Cursor;

use crate::bitstream::BitWriter;
use crate::error::Av1FgsError;
use crate::grain_params::ChromaGrainParams;
use crate::grain_table::GrainTable;
use crate::ivf::{IvfHeader, IvfWriter};
use crate::obu::{ObuHeader, ObuType, write_obu};
use crate::rewrite::{read_ivf_grain_params_reader, rewrite_ivf_io, scan_ivf_reader};

fn make_seq_payload(film_grain_present: bool) -> Vec<u8> {
    let mut writer = BitWriter::new();
    writer.write_bits(0, 3); // profile 0
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false); // timing_info_present_flag
    writer.write_bool(false); // initial_display_delay_present_flag
    writer.write_bits(0, 5);
    writer.write_bits(0, 12);
    writer.write_bits(8, 5);
    writer.write_bool(false);
    writer.write_bits(7, 4); // 8-bit width
    writer.write_bits(7, 4); // 8-bit height
    writer.write_bits(63, 8); // 64
    writer.write_bits(63, 8); // 64
    writer.write_bool(false); // frame_id_numbers_present_flag
    writer.write_bool(false); // use_128x128_superblock
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(true); // enable_order_hint
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(true);
    writer.write_bool(true);
    writer.write_bits(6, 3); // 7-bit order_hint
    writer.write_bool(false); // enable_superres
    writer.write_bool(false); // enable_cdef
    writer.write_bool(false); // enable_restoration
    // color_config: 8-bit 4:2:0 limited
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bits(0, 2);
    writer.write_bool(false);
    writer.write_bool(film_grain_present);
    writer.write_trailing_bits();
    writer.into_bytes()
}

fn write_minimal_body(writer: &mut BitWriter, is_intra: bool) {
    writer.write_bool(true); // uniform tile (1x1)
    writer.write_bits(100, 8); // base_q_idx
    writer.write_bool(false); // y_dc
    writer.write_bool(false); // u_dc
    writer.write_bool(false); // u_ac
    writer.write_bool(false); // qmatrix
    writer.write_bool(false); // segmentation_enabled
    writer.write_bool(false); // delta_q_present
    writer.write_bits(0, 6);
    writer.write_bits(0, 6);
    writer.write_bits(0, 3);
    writer.write_bool(false);
    writer.write_bool(false); // tx_mode
    if !is_intra {
        writer.write_bool(false); // reference_select
    }
    writer.write_bool(false); // reduced_tx_set
    if !is_intra {
        for _ in 0..7 {
            writer.write_bool(false); // global_motion_params
        }
    }
}

fn make_key_frame_payload(order_hint: u32, tile_bytes: &[u8]) -> Vec<u8> {
    let mut writer = BitWriter::new();
    writer.write_bool(false); // show_existing_frame
    writer.write_bits(0, 2); // KEY_FRAME
    writer.write_bool(true); // show_frame
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bits(order_hint, 7);
    writer.write_bool(false);
    writer.write_bool(false);
    write_minimal_body(&mut writer, true);
    writer.write_byte_alignment();
    let mut out = writer.into_bytes();
    out.extend_from_slice(tile_bytes);
    out
}

fn make_inter_frame_payload(
    order_hint: u32,
    show_frame: bool,
    showable_frame: bool,
    refresh_flags: u8,
    tile_bytes: &[u8],
) -> Vec<u8> {
    let mut writer = BitWriter::new();
    writer.write_bool(false); // show_existing_frame
    writer.write_bits(1, 2); // INTER_FRAME
    writer.write_bool(show_frame);
    if !show_frame {
        writer.write_bool(showable_frame);
    }
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bits(order_hint, 7);
    writer.write_bits(7, 3);
    writer.write_bits(u32::from(refresh_flags), 8);
    writer.write_bool(false);
    for _ in 0..7 {
        writer.write_bits(0, 3);
    }
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(true);
    writer.write_bool(false);
    writer.write_bool(false);
    write_minimal_body(&mut writer, false);
    writer.write_byte_alignment();
    let mut out = writer.into_bytes();
    out.extend_from_slice(tile_bytes);
    out
}

fn make_show_existing_payload(slot: u32) -> Vec<u8> {
    let mut writer = BitWriter::new();
    writer.write_bool(true);
    writer.write_bits(slot, 3);
    writer.write_trailing_bits();
    writer.into_bytes()
}

fn obu_bytes(obu_type: ObuType, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    write_obu(
        ObuHeader {
            obu_type,
            has_extension: false,
            has_size_field: true,
            temporal_id: 0,
            spatial_id: 0,
        },
        payload,
        &mut out,
    );
    out
}

fn build_ivf_with_pts(header: IvfHeader, packets: &[(u64, Vec<u8>)]) -> Vec<u8> {
    let mut writer = IvfWriter::new(Cursor::new(Vec::new()), header).expect("IvfWriter::new");
    for (pts, tu) in packets {
        writer.write_packet(*pts, tu).expect("write_packet");
    }
    let (cursor, _) = writer.finish().expect("finish");
    cursor.into_inner()
}

fn assert_invalid_line(text: &str, expected_line: usize, label: &str) {
    let err = GrainTable::parse(text).expect_err(label);
    match err {
        Av1FgsError::InvalidGrainTable { line, .. } => {
            assert_eq!(line, expected_line, "{label}: got {err}");
        },
        other => panic!("{label}: expected InvalidGrainTable, got {other:?}"),
    }
}

#[test]
fn header_only_table_parses_to_empty() {
    let table = GrainTable::parse("filmgrn1\n").expect("header-only table parses");
    assert!(table.is_empty());
    assert_eq!(table.len(), 0);
    assert_eq!(table.lookup(0), None);
}

#[test]
fn bom_crlf_comments_blank_lines_and_extra_whitespace_parse_cleanly() {
    let text = "\u{FEFF}# leading comment\r\n\r\nfilmgrn1   # magic comment\r\n\r\n\
        E   0   1000000   1   7391   1   # entry comment\r\n\
        \tp 0 7 1 9 0 1 128 192 256 128 192 256\r\n\
        \tsY 2   0 20   255 30  # inline\r\n\
        \tsCb 0\r\n\
        \tsCr 0\r\n\
        \tcY\r\n\
        \tcCb 0\r\n\
        \tcCr 0\r\n";

    let table = GrainTable::parse(text).expect("parse with BOM/CRLF/comments");
    assert_eq!(table.len(), 1);
    let params = table.lookup(0).expect("lookup 0");
    assert_eq!(params.seed, 7391);
    assert_eq!(params.ar_coeff_lag, 0);
    assert_eq!(params.ar_shift, 7);
    assert_eq!(params.grain_scale_shift, 1);
    assert_eq!(params.scaling_shift, 9);
    assert!(params.overlap_flag);
    assert_eq!(params.luma_points, vec![(0, 20), (255, 30)]);
    assert!(params.luma_ar_coeffs.is_empty());
    assert!(params.chroma.is_none());
}

#[test]
fn multi_entry_gaps_update_params_reuse_cfl_empty_sy_and_max_end_ts() {
    let text = "filmgrn1\n\
        E 0 1000 1 111 1\n\
        \tp 1 7 0 9 0 1 140 180 240 132 200 264\n\
        \tsY 2 0 20 255 40\n\
        \tsCb 2 0 10 255 15\n\
        \tsCr 2 0 8 255 12\n\
        \tcY 1 -2 3 -4\n\
        \tcCb 2 -1 0 1 5\n\
        \tcCr -2 1 0 -1 -5\n\
        E 1000 2000 0 0 0\n\
        E 2000 3000 1 222 0\n\
        E 3000 4000 1 333 1\n\
        \tp 1 6 2 8 1 0 128 192 256 128 192 256\n\
        \tsY 2 0 30 255 30\n\
        \tcY 1 2 3 4\n\
        \tcCb 5 6 7 8 9\n\
        \tcCr -5 -6 -7 -8 -9\n\
        E 4000 9223372036854775807 1 444 1\n\
        \tp 0 7 0 9 0 1 128 192 256 128 192 256\n\
        \tsY 0\n\
        \tsCb 2 0 12 255 12\n\
        \tsCr 0\n\
        E 9223372036854775807 18446744073709551615 1 555 1\n\
        \tp 0 7 0 9 0 1 128 192 256 128 192 256\n\
        \tsY 1 128 16\n";

    let table = GrainTable::parse(text).expect("parse multi-entry");
    assert_eq!(table.len(), 6);

    // Entry 0
    let e0 = table.lookup(500).expect("e0");
    assert_eq!(e0.seed, 111);
    assert_eq!(e0.ar_coeff_lag, 1);

    // Entry 1: explicit apply_grain = 0 gap
    assert_eq!(table.lookup(1000), None);
    assert_eq!(table.lookup(1999), None);

    // Entry 2: update_params = 0 across an apply_grain = 0 gap reuses Entry 0 with seed 222
    let e2 = table.lookup(2000).expect("e2");
    let mut expected_e2 = e0.clone();
    expected_e2.seed = 222;
    assert_eq!(e2, &expected_e2);

    // Entry 3: cfl = 1 with omitted sCb/sCr
    let e3 = table.lookup(3500).expect("e3");
    assert_eq!(e3.seed, 333);
    assert!(!e3.overlap_flag);
    let c3 = e3.chroma.as_ref().expect("cfl chroma");
    assert!(c3.chroma_scaling_from_luma);
    assert!(c3.cb_points.is_empty());
    assert!(c3.cr_points.is_empty());
    assert_eq!(c3.cb_ar_coeffs, vec![5, 6, 7, 8, 9]);
    assert_eq!(c3.cr_ar_coeffs, vec![-5, -6, -7, -8, -9]);

    // Entry 4: sY 0 with active Cb and i64::MAX end_ts
    let e4 = table.lookup(5000).expect("e4");
    assert_eq!(e4.seed, 444);
    assert!(e4.luma_points.is_empty());
    let c4 = e4.chroma.as_ref().expect("active cb");
    assert_eq!(c4.cb_points, vec![(0, 12), (255, 12)]);
    assert!(c4.cr_points.is_empty());

    // Entry 5: u64::MAX end_ts
    let e5 = table.lookup(i64::MAX as u64).expect("e5");
    assert_eq!(e5.seed, 555);
}

#[test]
fn unsorted_and_overlapping_entries_use_first_match_semantics() {
    let text = "filmgrn1\n\
        E 100 300 1 111 1\n\
        \tp 0 7 0 9 0 1 128 192 256 128 192 256\n\
        \tsY 1 128 20\n\
        E 0 200 1 222 1\n\
        \tp 0 7 0 9 0 1 128 192 256 128 192 256\n\
        \tsY 1 128 30\n";

    let table = GrainTable::parse(text).expect("overlapping table parses");
    assert_eq!(table.lookup(50).expect("50").seed, 222);
    assert_eq!(
        table.lookup(150).expect("150").seed,
        111,
        "overlapping timestamp must return first matching entry"
    );
    assert_eq!(table.lookup(250).expect("250").seed, 111);
    assert_eq!(table.lookup(300), None);
}

#[test]
fn chroma_normalization_handles_luma_only_and_single_active_chroma_plane() {
    // Luma-only with zeroed sCb/sCr sentinels and -128 cross-coeffs -> chroma: None.
    let luma_only = "filmgrn1\n\
        E 0 100 1 7391 1\n\
        \tp 1 7 0 9 0 1 140 180 240 132 200 264\n\
        \tsY 2 0 30 255 30\n\
        \tsCb 2 0 0 255 0\n\
        \tsCr 2 0 0 255 0\n\
        \tcY 1 2 3 4\n\
        \tcCb 0 0 0 0 -128\n\
        \tcCr 0 0 0 0 -128\n";
    let parsed_luma = GrainTable::parse(luma_only).expect("luma-only parses");
    assert!(parsed_luma.lookup(0).expect("e0").chroma.is_none());

    // Active Cb, zeroed Cr sentinel -> Cr cleared and mult/offset reset to defaults.
    let single_chroma = "filmgrn1\n\
        E 0 100 1 7391 1\n\
        \tp 1 7 0 9 0 1 140 180 240 132 200 264\n\
        \tsY 2 0 30 255 30\n\
        \tsCb 2 0 24 255 24\n\
        \tsCr 2 0 0 255 0\n\
        \tcY 1 2 3 4\n\
        \tcCb 2 3 4 5 0\n\
        \tcCr 0 0 0 0 -128\n";
    let parsed_single = GrainTable::parse(single_chroma).expect("single chroma parses");
    let chroma = parsed_single
        .lookup(0)
        .expect("e0")
        .chroma
        .as_ref()
        .expect("active Cb");
    assert_eq!(chroma.cb_points, vec![(0, 24), (255, 24)]);
    assert_eq!(chroma.cb_ar_coeffs, vec![2, 3, 4, 5, 0]);
    assert_eq!(chroma.cb_mult, 140);
    assert_eq!(chroma.cb_luma_mult, 180);
    assert_eq!(chroma.cb_offset, 240);
    assert!(chroma.cr_points.is_empty());
    assert!(chroma.cr_ar_coeffs.is_empty());
    assert_eq!(chroma.cr_mult, ChromaGrainParams::DEFAULT_MULT);
    assert_eq!(chroma.cr_luma_mult, ChromaGrainParams::DEFAULT_LUMA_MULT);
    assert_eq!(chroma.cr_offset, ChromaGrainParams::DEFAULT_OFFSET);
}

#[test]
fn malformed_tables_fail_with_exact_line_numbers() {
    assert_invalid_line("", 1, "empty file");
    assert_invalid_line("notfilmgrn1\n", 1, "bad magic");
    assert_invalid_line("filmgrn1\nE 0 100 1 0\n", 2, "E too few tokens");
    assert_invalid_line("filmgrn1\nE 100 50 1 0 1\n", 2, "end_ts < start_ts");
    assert_invalid_line("filmgrn1\nE 0 100 1 70000 1\n", 2, "seed > 65535");
    assert_invalid_line("filmgrn1\nE 0 100 2 0 1\n", 2, "apply_grain > 1");
    assert_invalid_line("filmgrn1\nE 0 100 1 0 2\n", 2, "update_params > 1");
    assert_invalid_line("filmgrn1\nE 0 100 1 0 0\n", 2, "update_params=0 with no prior");
    assert_invalid_line(
        "filmgrn1\nE 0 100 0 0 0\n\tp 0 7 0 9 0 1 128 192 256 128 192 256\n",
        3,
        "p after apply_grain=0",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 0 1 128 192 256 128 192 256\n\tsY 1 0 10\n\
         E 100 200 1 2 0\n\tp 0 7 0 9 0 1 128 192 256 128 192 256\n",
        6,
        "p after update_params=0",
    );
    assert_invalid_line("filmgrn1\nE 0 100 1 1 1\n\tsY 1 0 10\n", 2, "missing p");
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 0 1 128 192 256 128 192\n",
        3,
        "p wrong token count (11)",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 0 1 128 192 256 128 192 256 0\n",
        3,
        "p wrong token count (13)",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 4 7 0 9 0 1 128 192 256 128 192 256\n",
        3,
        "ar_coeff_lag > 3",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 5 0 9 0 1 128 192 256 128 192 256\n",
        3,
        "ar_shift < 6",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 10 0 9 0 1 128 192 256 128 192 256\n",
        3,
        "ar_shift > 9",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 4 9 0 1 128 192 256 128 192 256\n",
        3,
        "grain_scale_shift > 3",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 7 0 1 128 192 256 128 192 256\n",
        3,
        "scaling_shift < 8",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 12 0 1 128 192 256 128 192 256\n",
        3,
        "scaling_shift > 11",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 2 1 128 192 256 128 192 256\n",
        3,
        "cfl > 1",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 0 2 128 192 256 128 192 256\n",
        3,
        "overlap > 1",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 0 1 128 192 512 128 192 256\n",
        3,
        "cb_offset > 511",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 0 1 128 192 256 128 192 512\n",
        3,
        "cr_offset > 511",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 0 1 128 192 256 128 192 256\n\
         \tp 0 7 0 9 0 1 128 192 256 128 192 256\n",
        4,
        "duplicate p",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 0 1 128 192 256 128 192 256\n\
         \tsY 15 0 1 1 1 2 1 3 1 4 1 5 1 6 1 7 1 8 1 9 1 10 1 11 1 12 1 13 1 14 1\n",
        4,
        "num_y_points > 14",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 0 1 128 192 256 128 192 256\n\
         \tsCb 11 0 1 1 1 2 1 3 1 4 1 5 1 6 1 7 1 8 1 9 1 10 1\n",
        4,
        "num_cb_points > 10",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 0 1 128 192 256 128 192 256\n\tsY 2 100 10 100 20\n",
        4,
        "non-ascending knots",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 0 1 128 192 256 128 192 256\n\tsY 2 0 10\n",
        4,
        "sY token count mismatch",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 1 7 0 9 0 1 128 192 256 128 192 256\n\
         \tsY 1 0 10\n\tcY 1 2 3 128\n",
        5,
        "coeff outside -128..=127",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 1 7 0 9 0 1 128 192 256 128 192 256\n\
         \tsY 1 0 10\n\tcY 1 2 3\n",
        5,
        "cY wrong count",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 1 1 128 192 256 128 192 256\n\
         \tsY 1 0 10\n\tsCb 1 0 10\n",
        5,
        "non-empty sCb when cfl=1",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 0 7 0 9 0 1 128 192 256 128 192 256\n\
         \tsY 1 0 10\n\tsY 1 0 20\n",
        5,
        "duplicate sY",
    );
    assert_invalid_line(
        "filmgrn1\nE 0 100 1 1 1\n\tp 1 7 0 9 0 1 128 192 256 128 192 256\n\
         \tsY 1 0 10\n\tcY 0 0 0 0\n\tcY 0 0 0 0\n",
        6,
        "duplicate cY",
    );
    assert_invalid_line("filmgrn1\nX 1 2 3\n", 2, "unknown prefix");
}

#[test]
fn cfr_timestamp_mapping_matches_abutting_and_half_frame_shifted_tables() {
    // Abutting half-open entries at 24000/1001 (~417083 ticks/frame).
    let abutting = "filmgrn1\n\
        E 0 417083 1 10 1\n\
        \tp 0 7 0 9 0 1 128 192 256 128 192 256\n\
        \tsY 1 128 20\n\
        E 417083 834167 1 20 1\n\
        \tp 0 7 0 9 0 1 128 192 256 128 192 256\n\
        \tsY 1 128 30\n";
    let t_ab = GrainTable::parse(abutting).expect("abutting");
    let map_ab = t_ab.to_frame_grain_map_cfr(3, (24_000, 1_001)).expect("cfr map");
    assert_eq!(map_ab.get(0).expect("f0").seed, 10);
    assert_eq!(map_ab.get(1).expect("f1").seed, 20);
    assert!(map_ab.get(2).is_none());

    // av-denoise-core half-frame-shifted 1-tick-gapped entries.
    let shifted = "filmgrn1\n\
        E 0 208541 1 100 1\n\
        \tp 0 7 0 9 0 1 128 192 256 128 192 256\n\
        \tsY 1 128 20\n\
        E 208542 625624 1 200 1\n\
        \tp 0 7 0 9 0 1 128 192 256 128 192 256\n\
        \tsY 1 128 30\n";
    let t_sh = GrainTable::parse(shifted).expect("shifted");
    let map_sh = t_sh
        .to_frame_grain_map_cfr(2, (24_000, 1_001))
        .expect("cfr shifted");
    assert_eq!(map_sh.get(0).expect("f0").seed, 100);
    assert_eq!(map_sh.get(1).expect("f1").seed, 200);
}

#[test]
fn ivf_display_pts_records_show_existing_tu_pts_and_supports_vfr_and_edge_cases() {
    let seq_obu = obu_bytes(ObuType::SequenceHeader, &make_seq_payload(false));
    let td_obu = obu_bytes(ObuType::TemporalDelimiter, &[]);

    // TU 0 (pts=0): Key (display 0)
    let mut tu0 = Vec::new();
    tu0.extend_from_slice(&td_obu);
    tu0.extend_from_slice(&seq_obu);
    tu0.extend_from_slice(&obu_bytes(ObuType::Frame, &make_key_frame_payload(0, &[0xAA])));

    // TU 1 (pts=42): invisible altref (slot 2) + shown Inter (display 1)
    let mut tu1 = Vec::new();
    tu1.extend_from_slice(&td_obu);
    tu1.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(2, false, true, 1 << 2, &[0xBB]),
    ));
    tu1.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(1, true, true, 1 << 0, &[0xCC]),
    ));

    // TU 2 (pts=125): show_existing_frame pointing to slot 2 (display 2, VFR jump to 125ms)
    let mut tu2 = Vec::new();
    tu2.extend_from_slice(&td_obu);
    tu2.extend_from_slice(&obu_bytes(ObuType::FrameHeader, &make_show_existing_payload(2)));

    let vfr_header = IvfHeader {
        width: 64,
        height: 64,
        timebase_den: 1000,
        timebase_num: 1,
        frame_count: 0,
        reserved: 0,
    };
    let ivf = build_ivf_with_pts(
        vfr_header,
        &[(0, tu0.clone()), (42, tu1.clone()), (125, tu2.clone())],
    );
    let index = scan_ivf_reader(Cursor::new(&ivf)).expect("scan VFR IVF");
    assert_eq!(
        index.display_pts(),
        &[0, 42, 125],
        "display_pts must record show_existing TU's PTS (125), not invisible altref coding TU's PTS (42)"
    );

    // Table covering 0..50ms (seed 10), 50..100ms (gap), 100..200ms (seed 30)
    let table_text = "filmgrn1\n\
        E 0 500000 1 10 1\n\
        \tp 1 7 1 9 0 0 140 180 240 132 200 264\n\
        \tsY 2 0 20 255 30\n\
        \tsCb 2 0 10 255 12\n\
        \tsCr 2 0 8 255 14\n\
        \tcY 1 -2 3 -4\n\
        \tcCb 2 -1 0 1 5\n\
        \tcCr -2 1 0 -1 -5\n\
        E 1000000 2000000 1 30 0\n";
    let table = GrainTable::parse(table_text).expect("parse VFR table");
    let grain_map = table
        .to_frame_grain_map_for_ivf(&index, None)
        .expect("map VFR IVF");
    assert_eq!(grain_map.get(0).expect("d0").seed, 10);
    assert_eq!(grain_map.get(1).expect("d1").seed, 10);
    assert_eq!(grain_map.get(2).expect("d2").seed, 30);

    // Full in-memory rewrite + field-for-field readback via read_ivf_grain_params_reader.
    let (rewritten_cursor, _) =
        rewrite_ivf_io(Cursor::new(&ivf), Cursor::new(Vec::new()), &index, &grain_map)
            .expect("rewrite VFR IVF");
    let readback =
        read_ivf_grain_params_reader(Cursor::new(rewritten_cursor.into_inner())).expect("readback");
    assert_eq!(readback.len(), 3);
    for (frame_idx, actual) in readback.iter().enumerate() {
        assert_eq!(
            actual.as_ref(),
            grain_map.get(frame_idx as u64),
            "frame {frame_idx} readback must match grain_map field-for-field"
        );
    }

    // Constant-PTS IVF falls back to display-index timing from IVF header timebase (24/1).
    let const_header = IvfHeader {
        width: 64,
        height: 64,
        timebase_den: 24,
        timebase_num: 1,
        frame_count: 0,
        reserved: 0,
    };
    let const_ivf = build_ivf_with_pts(
        const_header,
        &[(0, tu0.clone()), (0, tu1.clone()), (0, tu2.clone())],
    );
    let const_index = scan_ivf_reader(Cursor::new(&const_ivf)).expect("scan const PTS");
    let const_map = table
        .to_frame_grain_map_for_ivf(&const_index, None)
        .expect("const PTS fallback");
    // At 24 fps: frame 0 -> 0, frame 1 -> 416667 (< 500000 -> seed 10), frame 2 -> 833333 (gap -> None).
    assert_eq!(const_map.get(0).expect("c0").seed, 10);
    assert_eq!(const_map.get(1).expect("c1").seed, 10);
    assert!(const_map.get(2).is_none());

    // Non-zero starting PTS maps against absolute PTS; fps_override switches to 0-based CFR.
    let offset_ivf = build_ivf_with_pts(
        vfr_header,
        &[(100, tu0.clone()), (142, tu1.clone()), (183, tu2.clone())],
    );
    let offset_index = scan_ivf_reader(Cursor::new(&offset_ivf)).expect("scan offset PTS");
    let abs_map = table
        .to_frame_grain_map_for_ivf(&offset_index, None)
        .expect("absolute PTS map");
    assert_eq!(abs_map.get(0).expect("abs0").seed, 30);
    assert_eq!(abs_map.get(1).expect("abs1").seed, 30);
    assert_eq!(abs_map.get(2).expect("abs2").seed, 30);

    let cfr_override_map = table
        .to_frame_grain_map_for_ivf(&offset_index, Some((24, 1)))
        .expect("fps override map");
    assert_eq!(cfr_override_map.get(0).expect("ov0").seed, 10);
    assert_eq!(cfr_override_map.get(1).expect("ov1").seed, 10);
    assert!(cfr_override_map.get(2).is_none());

    // Overflowing/corrupt PTS (AV_NOPTS_VALUE = 0x8000_0000_0000_0000) returns InvalidTiming.
    let corrupt_ivf = build_ivf_with_pts(
        const_header,
        &[
            (0x8000_0000_0000_0000u64, tu0.clone()),
            (1, tu1.clone()),
            (2, tu2.clone()),
        ],
    );
    let corrupt_index = scan_ivf_reader(Cursor::new(&corrupt_ivf)).expect("scan corrupt PTS");
    let err = table
        .to_frame_grain_map_for_ivf(&corrupt_index, None)
        .expect_err("overflowing PTS must fail with InvalidTiming");
    assert!(
        matches!(err, Av1FgsError::InvalidTiming(_)),
        "expected InvalidTiming, got {err:?}"
    );

    // Zero-timebase IVF rejected unless fps_override is Some.
    let zero_tb_header = IvfHeader {
        width: 64,
        height: 64,
        timebase_den: 0,
        timebase_num: 0,
        frame_count: 0,
        reserved: 0,
    };
    let zero_tb_ivf = build_ivf_with_pts(zero_tb_header, &[(0, tu0), (1, tu1), (2, tu2)]);
    let zero_tb_index = scan_ivf_reader(Cursor::new(&zero_tb_ivf)).expect("scan zero tb");
    let err_tb = table
        .to_frame_grain_map_for_ivf(&zero_tb_index, None)
        .expect_err("zero timebase without fps_override must fail");
    assert!(matches!(err_tb, Av1FgsError::InvalidTiming(_)));
    let ok_tb = table
        .to_frame_grain_map_for_ivf(&zero_tb_index, Some((24, 1)))
        .expect("zero timebase with fps_override succeeds");
    assert_eq!(ok_tb.len(), 3);
}
