use std::io::Cursor;

use crate::bitstream::{BitReader, BitWriter};
use crate::frame_header::parse_uncompressed_header;
use crate::frame_refs::{FrameLocation, RefSlots};
use crate::grain_params::{FilmGrainParams, parse_film_grain_params};
use crate::ivf::{IvfHeader, IvfReader, IvfWriter};
use crate::obu::{ObuHeader, ObuType, parse_tu_obus, write_obu};
use crate::rewrite::{
    FrameGrainMap,
    read_ivf_grain_params_reader,
    rewrite_ivf_io,
    scan_ivf_reader,
    slice_and_rewrite_ivf_io,
    slice_ivf_raw_io,
};
use crate::seq_header::SequenceHeader;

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
    // loop_filter_params
    writer.write_bits(0, 6);
    writer.write_bits(0, 6);
    writer.write_bits(0, 3);
    writer.write_bool(false);
    // tx_mode
    writer.write_bool(false);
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

fn make_key_frame_payload(order_hint: u32, is_obu_frame: bool, tile_bytes: &[u8]) -> Vec<u8> {
    let mut writer = BitWriter::new();
    writer.write_bool(false); // show_existing_frame
    writer.write_bits(0, 2); // KEY_FRAME
    writer.write_bool(true); // show_frame
    writer.write_bool(false); // disable_cdf_update
    writer.write_bool(false); // allow_screen_content_tools
    writer.write_bool(false); // frame_size_override_flag
    writer.write_bits(order_hint, 7);
    writer.write_bool(false); // render_and_frame_size_different
    writer.write_bool(false); // disable_frame_end_update_cdf
    write_minimal_body(&mut writer, true);
    if is_obu_frame {
        writer.write_byte_alignment();
        let mut out = writer.into_bytes();
        out.extend_from_slice(tile_bytes);
        out
    } else {
        writer.write_trailing_bits();
        writer.into_bytes()
    }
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
    writer.write_bool(false); // error_resilient_mode
    writer.write_bool(false); // disable_cdf_update
    writer.write_bool(false); // allow_screen_content_tools
    writer.write_bool(false); // frame_size_override_flag
    writer.write_bits(order_hint, 7);
    writer.write_bits(7, 3); // primary_ref_frame = NONE
    writer.write_bits(u32::from(refresh_flags), 8);
    writer.write_bool(false); // frame_refs_short_signaling
    for _ in 0..7 {
        writer.write_bits(0, 3); // ref_frame_idx
    }
    writer.write_bool(false); // render_and_frame_size_different
    writer.write_bool(false); // allow_high_precision_mv
    writer.write_bool(true); // is_filter_switchable
    writer.write_bool(false); // is_motion_mode_switchable
    writer.write_bool(false); // disable_frame_end_update_cdf
    write_minimal_body(&mut writer, false);
    writer.write_byte_alignment();
    let mut out = writer.into_bytes();
    out.extend_from_slice(tile_bytes);
    out
}

fn make_show_existing_payload(slot: u32) -> Vec<u8> {
    let mut writer = BitWriter::new();
    writer.write_bool(true); // show_existing_frame = 1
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

fn build_ivf(header: IvfHeader, tus: &[Vec<u8>]) -> Vec<u8> {
    let mut writer = IvfWriter::new(Cursor::new(Vec::new()), header).expect("IvfWriter::new");
    for (pts, tu) in tus.iter().enumerate() {
        writer.write_packet(pts as u64, tu).expect("write_packet");
    }
    let (cursor, _) = writer.finish().expect("finish");
    cursor.into_inner()
}

fn grain_with_seed(seed: u16) -> FilmGrainParams {
    FilmGrainParams {
        seed,
        ar_coeff_lag: 3,
        ar_shift: 7,
        scaling_shift: 9,
        grain_scale_shift: 0,
        overlap_flag: true,
        luma_points: vec![(0, 10), (64, 15), (128, 20), (192, 15), (255, 10)],
        luma_ar_coeffs: vec![0; 24],
        chroma: None,
    }
}

fn default_ivf_header() -> IvfHeader {
    IvfHeader {
        width: 64,
        height: 64,
        timebase_den: 24,
        timebase_num: 1,
        frame_count: 0,
        reserved: 0,
    }
}

/// Helper to extract `(seed, apply_grain)` from every frame OBU in an IVF.
fn extract_seeds(ivf: &[u8]) -> Vec<(usize, usize, Option<u16>)> {
    let mut reader = IvfReader::new(Cursor::new(ivf)).expect("IvfReader");
    let mut seq: Option<SequenceHeader> = None;
    let mut refs = RefSlots::new();
    let mut out = Vec::new();
    let mut tu_idx = 0usize;
    while let Some(pkt) = reader.next_packet().expect("next_packet") {
        let obus = parse_tu_obus(&pkt.payload).expect("parse_tu_obus");
        for (obu_idx, obu) in obus.iter().enumerate() {
            match obu.header.obu_type {
                ObuType::SequenceHeader => {
                    seq = Some(SequenceHeader::parse(obu.payload).expect("seq"));
                },
                ObuType::Frame | ObuType::FrameHeader => {
                    let s = seq.as_ref().expect("seq before frame");
                    let parsed = parse_uncompressed_header(
                        obu.payload,
                        s,
                        &refs,
                        obu.header.temporal_id,
                        obu.header.spatial_id,
                        FrameLocation { tu_idx, obu_idx },
                    )
                    .expect("frame header");
                    if parsed.has_film_grain_slot && s.film_grain_params_present {
                        let mut br = BitReader::new(obu.payload);
                        // Advance to fg_start_bit
                        for _ in 0..parsed.fg_start_bit {
                            let _ = br.read_bit().expect("skip");
                        }
                        let summary = parse_film_grain_params(
                            &mut br,
                            s,
                            parsed.frame_type == crate::frame_refs::FrameType::Inter,
                        )
                        .expect("grain");
                        out.push((tu_idx, obu_idx, summary.map(|g| g.seed)));
                    }

                    if parsed.show_existing_frame {
                        if let Some(idx) = parsed.frame_to_show_map_idx
                            && parsed.frame_type == crate::frame_refs::FrameType::Key
                        {
                            refs.refresh_all_from(idx);
                        }
                    } else if let Some(slot) = &parsed.next_slot_state {
                        refs.refresh(parsed.refresh_frame_flags, slot);
                    }
                },
                _ => {},
            }
        }
        tu_idx += 1;
    }

    out
}

#[test]
fn scan_and_rewrite_maps_invisible_altref_via_show_existing_frame() {
    let seq_obu = obu_bytes(ObuType::SequenceHeader, &make_seq_payload(false));
    let td_obu = obu_bytes(ObuType::TemporalDelimiter, &[]);

    // TU 0: Key (display 0)
    let mut tu0 = Vec::new();
    tu0.extend_from_slice(&td_obu);
    tu0.extend_from_slice(&seq_obu);
    tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0xAA, 0xBB]),
    ));

    // TU 1: invisible altref (show=0, showable=1, refreshes slot 2) + Inter (display 1)
    let mut tu1 = Vec::new();
    tu1.extend_from_slice(&td_obu);
    tu1.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(2, false, true, 1 << 2, &[0xCC]),
    ));
    tu1.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(1, true, true, 1 << 0, &[0xDD]),
    ));

    // TU 2: show_existing_frame pointing to slot 2 (display 2)
    let mut tu2 = Vec::new();
    tu2.extend_from_slice(&td_obu);
    tu2.extend_from_slice(&obu_bytes(ObuType::FrameHeader, &make_show_existing_payload(2)));

    let raw_ivf = build_ivf(default_ivf_header(), &[tu0, tu1, tu2]);
    let index = scan_ivf_reader(Cursor::new(&raw_ivf)).expect("scan_ivf");
    assert_eq!(index.display_frame_count(), 3);
    assert_eq!(index.display_width(), 64);
    assert_eq!(index.display_height(), 64);
    assert_eq!(index.reused_show_existing(), 0);

    let grain = FrameGrainMap::from_vec(vec![
        Some(grain_with_seed(100)),
        Some(grain_with_seed(200)),
        Some(grain_with_seed(300)),
    ]);

    let (cursor, written) =
        rewrite_ivf_io(Cursor::new(&raw_ivf), Cursor::new(Vec::new()), &index, &grain).expect("rewrite_ivf");
    assert_eq!(written, 3);
    let rewritten = cursor.into_inner();

    let rescan = scan_ivf_reader(Cursor::new(&rewritten)).expect("rescan rewritten");
    assert!(rescan.sequence().film_grain_params_present);
    assert_eq!(rescan.display_frame_count(), 3);

    let seeds = extract_seeds(&rewritten);
    assert_eq!(
        seeds,
        vec![
            (0, 2, Some(100)), // TU 0 key -> display 0
            (1, 1, Some(300)), // TU 1 invisible altref -> display 2!
            (1, 2, Some(200)), // TU 1 shown inter -> display 1
        ]
    );
}

#[test]
fn unshown_showable_frame_receives_apply_grain_zero() {
    let seq_obu = obu_bytes(ObuType::SequenceHeader, &make_seq_payload(false));
    let mut tu0 = seq_obu;
    tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0x11]),
    ));
    // TU 1: invisible showable altref that is NEVER shown via show_existing_frame
    let tu1 = obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(2, false, true, 1 << 3, &[0x22]),
    );

    let raw_ivf = build_ivf(default_ivf_header(), &[tu0, tu1]);
    let index = scan_ivf_reader(Cursor::new(&raw_ivf)).expect("scan");
    assert_eq!(index.display_frame_count(), 1);

    let grain = FrameGrainMap::from_vec(vec![Some(grain_with_seed(42))]);
    let (cursor, _) =
        rewrite_ivf_io(Cursor::new(&raw_ivf), Cursor::new(Vec::new()), &index, &grain).expect("rewrite");
    let seeds = extract_seeds(&cursor.into_inner());
    assert_eq!(seeds, vec![(0, 1, Some(42)), (1, 0, None)]);
}

#[test]
fn redundant_frame_header_does_not_advance_display_idx_and_rewrites_identically() {
    let seq_obu = obu_bytes(ObuType::SequenceHeader, &make_seq_payload(false));
    let key_hdr = make_key_frame_payload(0, false, &[]);

    let mut tu0 = seq_obu;
    tu0.extend_from_slice(&obu_bytes(ObuType::FrameHeader, &key_hdr));
    tu0.extend_from_slice(&obu_bytes(ObuType::RedundantFrameHeader, &key_hdr));
    tu0.extend_from_slice(&obu_bytes(ObuType::TileGroup, &[0xDE, 0xAD]));

    let raw_ivf = build_ivf(default_ivf_header(), &[tu0]);
    let index = scan_ivf_reader(Cursor::new(&raw_ivf)).expect("scan");
    assert_eq!(
        index.display_frame_count(),
        1,
        "OBU_REDUNDANT_FRAME_HEADER must not advance display_idx"
    );

    let grain = FrameGrainMap::from_vec(vec![Some(grain_with_seed(777))]);
    let (cursor, _) =
        rewrite_ivf_io(Cursor::new(&raw_ivf), Cursor::new(Vec::new()), &index, &grain).expect("rewrite");
    let rewritten = cursor.into_inner();

    let mut reader = IvfReader::new(Cursor::new(&rewritten)).expect("reader");
    let pkt = reader.next_packet().expect("pkt").expect("some");
    let obus = parse_tu_obus(&pkt.payload).expect("obus");
    assert_eq!(obus.len(), 4);
    assert_eq!(obus[1].header.obu_type, ObuType::FrameHeader);
    assert_eq!(obus[2].header.obu_type, ObuType::RedundantFrameHeader);
    assert_eq!(
        obus[1].payload, obus[2].payload,
        "OBU_REDUNDANT_FRAME_HEADER payload must match OBU_FRAME_HEADER byte-for-byte"
    );
    assert_eq!(obus[3].header.obu_type, ObuType::TileGroup);
    assert_eq!(obus[3].payload, &[0xDE, 0xAD]);
}

#[test]
fn reused_show_existing_frame_keeps_first_display_idx_and_counts_reuse() {
    let seq_obu = obu_bytes(ObuType::SequenceHeader, &make_seq_payload(false));
    let mut tu0 = seq_obu;
    tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0x01]),
    ));
    let tu1 = obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(1, false, true, 1 << 4, &[0x02]),
    );
    let tu2 = obu_bytes(ObuType::FrameHeader, &make_show_existing_payload(4));
    let tu3 = obu_bytes(ObuType::FrameHeader, &make_show_existing_payload(4));

    let raw_ivf = build_ivf(default_ivf_header(), &[tu0, tu1, tu2, tu3]);
    let index = scan_ivf_reader(Cursor::new(&raw_ivf)).expect("scan");
    assert_eq!(index.display_frame_count(), 3);
    assert_eq!(index.reused_show_existing(), 1);

    let grain = FrameGrainMap::from_vec(vec![
        Some(grain_with_seed(10)),
        Some(grain_with_seed(20)),
        Some(grain_with_seed(30)),
    ]);
    let (cursor, _) =
        rewrite_ivf_io(Cursor::new(&raw_ivf), Cursor::new(Vec::new()), &index, &grain).expect("rewrite");
    let seeds = extract_seeds(&cursor.into_inner());
    assert_eq!(
        seeds,
        vec![
            (0, 1, Some(10)),
            (1, 0, Some(20)), // keeps first display_idx = 1 (seed 20), not 30
        ]
    );
}

#[test]
fn slice_and_rewrite_inserts_seq_header_after_temporal_delimiter_and_maps_frames() {
    let seq_obu = obu_bytes(ObuType::SequenceHeader, &make_seq_payload(false));
    let td_obu = obu_bytes(ObuType::TemporalDelimiter, &[]);

    // 3 GOPs, 2 frames each (display frames 0..=1, 2..=3, 4..=5).
    // GOP 1's first TU intentionally omits OBU_SEQUENCE_HEADER and starts with OBU_TEMPORAL_DELIMITER!
    let mut gop0_tu0 = Vec::new();
    gop0_tu0.extend_from_slice(&td_obu);
    gop0_tu0.extend_from_slice(&seq_obu);
    gop0_tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0x10]),
    ));
    let mut gop0_tu1 = td_obu.clone();
    gop0_tu1.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(1, true, true, 1, &[0x11]),
    ));

    let mut gop1_tu0 = td_obu.clone(); // NO seq_obu here!
    gop1_tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0x20]),
    ));
    let mut gop1_tu1 = td_obu.clone();
    gop1_tu1.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(1, true, true, 1, &[0x21]),
    ));

    let mut gop2_tu0 = td_obu.clone();
    gop2_tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0x30]),
    ));
    let mut gop2_tu1 = td_obu.clone();
    gop2_tu1.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(1, true, true, 1, &[0x31]),
    ));

    // Test zero timebase fallback (timebase_den = 0 -> must become 24/1 in sliced IVF).
    let mut hdr = default_ivf_header();
    hdr.timebase_den = 0;
    hdr.timebase_num = 0;

    let raw_ivf = build_ivf(hdr, &[gop0_tu0, gop0_tu1, gop1_tu0, gop1_tu1, gop2_tu0, gop2_tu1]);
    let index = scan_ivf_reader(Cursor::new(&raw_ivf)).expect("scan 3-GOP IVF");
    assert_eq!(index.display_frame_count(), 6);
    assert_eq!(index.closed_gops().len(), 3);

    let grain = FrameGrainMap::from_vec((0..6u16).map(|i| Some(grain_with_seed(100 + i))).collect());

    // Slice window covering frame 3..=3 inside GOP 1 (display frames 2..=3).
    let (cursor, sliced_map) = slice_and_rewrite_ivf_io(
        Cursor::new(&raw_ivf),
        Cursor::new(Vec::new()),
        &index,
        std::slice::from_ref(&(3..=3)),
        &grain,
    )
    .expect("slice_and_rewrite_ivf");
    let sliced = cursor.into_inner();

    assert_eq!(sliced_map.total_frames, 2);
    assert_eq!(sliced_map.window_ranges, vec![1..=1]);

    // Check IVF header fallback timebase and strictly monotonic PTS 0, 1.
    let mut reader = IvfReader::new(Cursor::new(&sliced)).expect("sliced reader");
    assert_eq!(reader.header().timebase_den, 24);
    assert_eq!(reader.header().timebase_num, 1);
    assert_eq!(reader.header().frame_count, 2);

    let pkt0 = reader.next_packet().expect("pkt0").expect("some");
    assert_eq!(pkt0.pts, 0);
    let obus0 = parse_tu_obus(&pkt0.payload).expect("obus0");
    assert_eq!(
        obus0[0].header.obu_type,
        ObuType::TemporalDelimiter,
        "OBU_TEMPORAL_DELIMITER must remain first per AV1 §7.5"
    );
    assert_eq!(
        obus0[1].header.obu_type,
        ObuType::SequenceHeader,
        "patched OBU_SEQUENCE_HEADER must be inserted immediately after OBU_TEMPORAL_DELIMITER"
    );
    let parsed_seq = SequenceHeader::parse(obus0[1].payload).expect("seq");
    assert!(parsed_seq.film_grain_params_present);
    assert_eq!(obus0[2].header.obu_type, ObuType::Frame);

    let pkt1 = reader.next_packet().expect("pkt1").expect("some");
    assert_eq!(pkt1.pts, 1);
    assert!(reader.next_packet().expect("eof").is_none());

    let rescan = scan_ivf_reader(Cursor::new(&sliced)).expect("rescan sliced");
    assert_eq!(rescan.display_frame_count(), sliced_map.total_frames);
    let seeds = extract_seeds(&sliced);
    assert_eq!(seeds, vec![(0, 2, Some(102)), (1, 1, Some(103))]);
}

#[test]
fn slice_and_rewrite_without_intermediate_keyframes_falls_back_to_single_gop() {
    let seq_obu = obu_bytes(ObuType::SequenceHeader, &make_seq_payload(false));
    let mut tu0 = seq_obu;
    tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0x01]),
    ));
    let tu1 = obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(1, true, true, 1, &[0x02]),
    );
    let tu2 = obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(2, true, true, 1, &[0x03]),
    );

    let raw_ivf = build_ivf(default_ivf_header(), &[tu0, tu1, tu2]);
    let index = scan_ivf_reader(Cursor::new(&raw_ivf)).expect("scan");
    assert_eq!(index.closed_gops().len(), 1);

    let grain = FrameGrainMap::new(3);
    let (cursor, sliced_map) = slice_and_rewrite_ivf_io(
        Cursor::new(&raw_ivf),
        Cursor::new(Vec::new()),
        &index,
        std::slice::from_ref(&(1..=2)),
        &grain,
    )
    .expect("slice single gop");
    assert_eq!(sliced_map.total_frames, 3);
    assert_eq!(sliced_map.window_ranges, vec![1..=2]);
    let rescan = scan_ivf_reader(Cursor::new(cursor.into_inner())).expect("rescan");
    assert_eq!(rescan.display_frame_count(), 3);
}

#[test]
fn slice_and_rewrite_covers_leading_invisible_keyframe_before_later_shown_keyframe() {
    let seq_obu = obu_bytes(ObuType::SequenceHeader, &make_seq_payload(false));
    let td_obu = obu_bytes(ObuType::TemporalDelimiter, &[]);

    // TU 0: invisible keyframe (show_frame = 0, showable_frame = 1, refreshes slot 0)
    let mut kw = BitWriter::new();
    kw.write_bool(false); // show_existing_frame
    kw.write_bits(0, 2); // KEY_FRAME
    kw.write_bool(false); // show_frame = 0
    kw.write_bool(true); // showable_frame = 1
    kw.write_bool(false); // error_resilient_mode
    kw.write_bool(false); // disable_cdf_update
    kw.write_bool(false); // allow_screen_content_tools
    kw.write_bool(false); // frame_size_override_flag
    kw.write_bits(0, 7); // order_hint
    kw.write_bits(1, 8); // refresh slot 0
    kw.write_bool(false); // render_and_frame_size_different
    kw.write_bool(false); // disable_frame_end_update_cdf
    write_minimal_body(&mut kw, true);
    kw.write_byte_alignment();
    let mut inv_key = kw.into_bytes();
    inv_key.push(0xAA);

    let mut tu0 = Vec::new();
    tu0.extend_from_slice(&td_obu);
    tu0.extend_from_slice(&seq_obu);
    tu0.extend_from_slice(&obu_bytes(ObuType::Frame, &inv_key));

    // TU 1: show_existing_frame pointing to slot 0 (display frame 0)
    let mut tu1 = td_obu.clone();
    tu1.extend_from_slice(&obu_bytes(ObuType::FrameHeader, &make_show_existing_payload(0)));

    // TU 2: shown KEY_FRAME (display frame 1)
    let mut tu2 = td_obu;
    tu2.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(1, true, &[0xBB]),
    ));

    let raw_ivf = build_ivf(default_ivf_header(), &[tu0, tu1, tu2]);
    let index = scan_ivf_reader(Cursor::new(&raw_ivf)).expect("scan");
    assert_eq!(index.display_frame_count(), 2);
    assert_eq!(
        index.closed_gops().len(),
        2,
        "leading invisible-keyframe span and later shown keyframe must both be covered"
    );

    let grain = FrameGrainMap::from_vec(vec![Some(grain_with_seed(111)), Some(grain_with_seed(222))]);
    let (cursor, sliced_map) = slice_and_rewrite_ivf_io(
        Cursor::new(&raw_ivf),
        Cursor::new(Vec::new()),
        &index,
        std::slice::from_ref(&(0..=0)),
        &grain,
    )
    .expect("slicing frame 0 must succeed");
    assert_eq!(sliced_map.total_frames, 1);
    assert_eq!(sliced_map.window_ranges, vec![0..=0]);

    let rescan = scan_ivf_reader(Cursor::new(cursor.into_inner())).expect("rescan sliced");
    assert_eq!(rescan.display_frame_count(), 1);
}

#[test]
fn read_ivf_grain_params_resolves_update_grain_zero_and_show_existing_keyframe() {
    use crate::grain_params::write_film_grain_params;

    let seq_payload = make_seq_payload(true);
    let seq = SequenceHeader::parse(&seq_payload).expect("seq");
    let seq_obu = obu_bytes(ObuType::SequenceHeader, &seq_payload);
    let td_obu = obu_bytes(ObuType::TemporalDelimiter, &[]);

    let key_grain = grain_with_seed(1111);

    // TU 0: invisible KEY frame (show_frame = 0, showable_frame = 1, refreshes slot 2) with key_grain.
    let mut kw = BitWriter::new();
    kw.write_bool(false); // show_existing_frame
    kw.write_bits(0, 2); // KEY_FRAME
    kw.write_bool(false); // show_frame = 0
    kw.write_bool(true); // showable_frame = 1
    kw.write_bool(false); // error_resilient_mode
    kw.write_bool(false); // disable_cdf_update
    kw.write_bool(false); // allow_screen_content_tools
    kw.write_bool(false); // frame_size_override_flag
    kw.write_bits(0, 7); // order_hint
    kw.write_bits(1 << 2, 8); // refresh slot 2 only
    kw.write_bool(false); // render_and_frame_size_different
    kw.write_bool(false); // disable_frame_end_update_cdf
    write_minimal_body(&mut kw, true);
    write_film_grain_params(&mut kw, Some(&key_grain), &seq, false);
    kw.write_byte_alignment();
    let mut inv_key = kw.into_bytes();
    inv_key.push(0xAA);

    let mut tu0 = Vec::new();
    tu0.extend_from_slice(&td_obu);
    tu0.extend_from_slice(&seq_obu);
    tu0.extend_from_slice(&obu_bytes(ObuType::Frame, &inv_key));

    // TU 1: show_existing_frame pointing to slot 2 (keyframe refreshes ALL 8 slots, display 0).
    let mut tu1 = td_obu.clone();
    tu1.extend_from_slice(&obu_bytes(ObuType::FrameHeader, &make_show_existing_payload(2)));

    // TU 2: INTER frame (display 1) using update_grain = 0 referencing slot 5 (populated by keyframe refresh_all_from!).
    let mut iw = BitWriter::new();
    iw.write_bool(false); // show_existing_frame
    iw.write_bits(1, 2); // INTER_FRAME
    iw.write_bool(true); // show_frame = 1
    iw.write_bool(false); // error_resilient_mode
    iw.write_bool(false); // disable_cdf_update
    iw.write_bool(false); // allow_screen_content_tools
    iw.write_bool(false); // frame_size_override_flag
    iw.write_bits(1, 7); // order_hint
    iw.write_bits(7, 3); // primary_ref_frame = NONE
    iw.write_bits(1 << 0, 8); // refresh slot 0
    iw.write_bool(false); // frame_refs_short_signaling
    for _ in 0..7 {
        iw.write_bits(0, 3);
    }
    iw.write_bool(false); // render_and_frame_size_different
    iw.write_bool(false); // allow_high_precision_mv
    iw.write_bool(true); // is_filter_switchable
    iw.write_bool(false); // is_motion_mode_switchable
    iw.write_bool(false); // disable_frame_end_update_cdf
    write_minimal_body(&mut iw, false);
    // film_grain_params: apply_grain=1, seed=2222, update_grain=0, ref_idx=5
    iw.write_bool(true);
    iw.write_bits(2222, 16);
    iw.write_bool(false);
    iw.write_bits(5, 3);
    iw.write_byte_alignment();
    let mut inter_ref = iw.into_bytes();
    inter_ref.push(0xBB);

    let mut tu2 = td_obu;
    tu2.extend_from_slice(&obu_bytes(ObuType::Frame, &inter_ref));

    let ivf = build_ivf(default_ivf_header(), &[tu0, tu1, tu2]);
    let readback = read_ivf_grain_params_reader(Cursor::new(&ivf)).expect("read_ivf_grain_params");
    assert_eq!(readback.len(), 2);
    assert_eq!(readback[0], Some(key_grain.clone()));

    let mut expected_inter = key_grain;
    expected_inter.seed = 2222;
    assert_eq!(readback[1], Some(expected_inter));
}

#[test]
fn closed_gop_records_exact_packet_byte_offsets() {
    let seq_obu = obu_bytes(ObuType::SequenceHeader, &make_seq_payload(false));
    let td_obu = obu_bytes(ObuType::TemporalDelimiter, &[]);

    let mut gop0_tu0 = td_obu.clone();
    gop0_tu0.extend_from_slice(&seq_obu);
    gop0_tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0x10]),
    ));
    let mut gop0_tu1 = td_obu.clone();
    gop0_tu1.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(1, true, true, 1, &[0x11, 0x12]),
    ));
    let mut gop1_tu0 = td_obu.clone();
    gop1_tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0x20, 0x21, 0x22]),
    ));
    let mut gop2_tu0 = td_obu;
    gop2_tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0x30]),
    ));

    let tus = [gop0_tu0, gop0_tu1, gop1_tu0, gop2_tu0];
    let expected_gop0_offset = 32u64;
    let expected_gop1_offset = expected_gop0_offset + (12 + tus[0].len() as u64) + (12 + tus[1].len() as u64);
    let expected_gop2_offset = expected_gop1_offset + (12 + tus[2].len() as u64);

    let raw_ivf = build_ivf(default_ivf_header(), &tus);
    let index = scan_ivf_reader(Cursor::new(&raw_ivf)).expect("scan multi-GOP IVF");
    assert_eq!(index.closed_gops().len(), 3);
    assert_eq!(index.closed_gops()[0].start_byte_offset, expected_gop0_offset);
    assert_eq!(index.closed_gops()[1].start_byte_offset, expected_gop1_offset);
    assert_eq!(index.closed_gops()[2].start_byte_offset, expected_gop2_offset);
}

#[test]
fn slice_and_rewrite_ivf_seek_preserves_midstream_sequence_header_and_matches_sequential() {
    let seq_clean = obu_bytes(ObuType::SequenceHeader, &make_seq_payload(false));
    let seq_with_fg = obu_bytes(ObuType::SequenceHeader, &make_seq_payload(true));
    let td_obu = obu_bytes(ObuType::TemporalDelimiter, &[]);

    // GOP 0: film_grain_params_present = false
    let mut gop0_tu0 = td_obu.clone();
    gop0_tu0.extend_from_slice(&seq_clean);
    gop0_tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0x10]),
    ));
    let mut gop0_tu1 = td_obu.clone();
    gop0_tu1.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(1, true, true, 1, &[0x11]),
    ));

    // GOP 1 (skipped during slice): emits a mid-stream OBU_SEQUENCE_HEADER update
    let mut gop1_tu0 = td_obu.clone();
    gop1_tu0.extend_from_slice(&seq_with_fg);
    let gop1_key = {
        let mut bw = BitWriter::new();
        bw.write_bool(false);
        bw.write_bits(0, 2);
        bw.write_bool(true);
        bw.write_bool(false);
        bw.write_bool(false);
        bw.write_bool(false);
        bw.write_bits(0, 7);
        bw.write_bool(false);
        bw.write_bool(false);
        write_minimal_body(&mut bw, true);
        bw.write_bool(false); // apply_grain = 0
        bw.write_byte_alignment();
        let mut bytes = bw.into_bytes();
        bytes.push(0x20);
        bytes
    };
    gop1_tu0.extend_from_slice(&obu_bytes(ObuType::Frame, &gop1_key));

    // GOP 2 (selected after skipping GOP 1): omits inline OBU_SEQUENCE_HEADER, inheriting GOP 1's!
    let gop2_key = {
        let mut bw = BitWriter::new();
        bw.write_bool(false);
        bw.write_bits(0, 2);
        bw.write_bool(true);
        bw.write_bool(false);
        bw.write_bool(false);
        bw.write_bool(false);
        bw.write_bits(0, 7);
        bw.write_bool(false);
        bw.write_bool(false);
        write_minimal_body(&mut bw, true);
        bw.write_bool(false); // apply_grain = 0
        bw.write_byte_alignment();
        let mut bytes = bw.into_bytes();
        bytes.push(0x30);
        bytes
    };
    let mut gop2_tu0 = td_obu;
    gop2_tu0.extend_from_slice(&obu_bytes(ObuType::Frame, &gop2_key));

    let raw_ivf = build_ivf(default_ivf_header(), &[gop0_tu0, gop0_tu1, gop1_tu0, gop2_tu0]);
    let index = scan_ivf_reader(Cursor::new(&raw_ivf)).expect("scan 3-GOP IVF");
    assert_eq!(index.display_frame_count(), 4);
    assert_eq!(index.closed_gops().len(), 3);

    let grain = FrameGrainMap::from_vec((0..4u16).map(|i| Some(grain_with_seed(500 + i))).collect());
    // Select GOP 0 (frame 0) and GOP 2 (frame 3), skipping GOP 1 (frame 2).
    let (cursor, sliced_map) = slice_and_rewrite_ivf_io(
        Cursor::new(&raw_ivf),
        Cursor::new(Vec::new()),
        &index,
        &[0..=0, 3..=3],
        &grain,
    )
    .expect("seek-based slice_and_rewrite_ivf");
    let sliced = cursor.into_inner();
    assert_eq!(sliced_map.total_frames, 3);
    assert_eq!(sliced_map.window_ranges, vec![0..=0, 2..=2]);

    let readback = read_ivf_grain_params_reader(Cursor::new(&sliced)).expect("readback sliced grain");
    assert_eq!(readback.len(), 3);
    assert_eq!(readback[0].as_ref().map(|g| g.seed), Some(500));
    assert_eq!(readback[1].as_ref().map(|g| g.seed), Some(501));
    assert_eq!(readback[2].as_ref().map(|g| g.seed), Some(503));
}

#[test]
fn slice_ivf_raw_copies_clean_gops_verbatim_and_injects_missing_seq_hdr() {
    let seq_obu = obu_bytes(ObuType::SequenceHeader, &make_seq_payload(false));
    let td_obu = obu_bytes(ObuType::TemporalDelimiter, &[]);

    let mut gop0_tu0 = td_obu.clone();
    gop0_tu0.extend_from_slice(&seq_obu);
    gop0_tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0x10]),
    ));
    let mut gop1_tu0 = td_obu.clone();
    gop1_tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0x20]),
    ));
    // GOP 2 omits OBU_SEQUENCE_HEADER on its first TU, and has a second TU copied verbatim.
    let mut gop2_tu0 = td_obu.clone();
    gop2_tu0.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_key_frame_payload(0, true, &[0x30]),
    ));
    let mut gop2_tu1 = td_obu;
    gop2_tu1.extend_from_slice(&obu_bytes(
        ObuType::Frame,
        &make_inter_frame_payload(1, true, true, 1, &[0x31]),
    ));

    let raw_ivf = build_ivf(
        default_ivf_header(),
        &[gop0_tu0.clone(), gop1_tu0, gop2_tu0, gop2_tu1.clone()],
    );
    let index = scan_ivf_reader(Cursor::new(&raw_ivf)).expect("scan clean 3-GOP IVF");
    assert!(!index.sequence().film_grain_params_present);

    // Slice GOP 0 (frame 0) and GOP 2 (frame 3), skipping GOP 1.
    let (cursor, sliced_map) = slice_ivf_raw_io(
        Cursor::new(&raw_ivf),
        Cursor::new(Vec::new()),
        &index,
        &[0..=0, 3..=3],
    )
    .expect("slice_ivf_raw");
    let sliced = cursor.into_inner();
    assert_eq!(sliced_map.total_frames, 3);
    assert_eq!(sliced_map.window_ranges, vec![0..=0, 2..=2]);

    let rescan = scan_ivf_reader(Cursor::new(&sliced)).expect("rescan raw-sliced IVF");
    assert_eq!(rescan.display_frame_count(), 3);
    assert!(
        !rescan.sequence().film_grain_params_present,
        "slice_ivf_raw must preserve film_grain_params_present == false"
    );

    let mut reader = IvfReader::new(Cursor::new(&sliced)).expect("read raw-sliced IVF");
    let pkt0 = reader.next_packet().expect("pkt0").expect("some");
    assert_eq!(
        pkt0.payload, gop0_tu0,
        "GOP 0 TU 0 with seq header copied verbatim"
    );
    let pkt1 = reader.next_packet().expect("pkt1").expect("some");
    let obus1 = parse_tu_obus(&pkt1.payload).expect("parse GOP 2 TU 0 OBUs");
    assert_eq!(obus1[0].header.obu_type, ObuType::TemporalDelimiter);
    assert_eq!(
        obus1[1].header.obu_type,
        ObuType::SequenceHeader,
        "raw_seq_obu must be injected after leading TemporalDelimiter"
    );
    assert_eq!(obus1[1].raw, seq_obu.as_slice());
    let pkt2 = reader.next_packet().expect("pkt2").expect("some");
    assert_eq!(pkt2.payload, gop2_tu1, "subsequent TU bytes copied verbatim");
    assert!(reader.next_packet().expect("eof").is_none());
}

#[test]
fn selected_gop_frames_counts_exact_covering_gop_frames() {
    let seq_obu = obu_bytes(ObuType::SequenceHeader, &make_seq_payload(false));
    let td_obu = obu_bytes(ObuType::TemporalDelimiter, &[]);

    let make_gop = |seed_byte: u8| {
        let mut tu0 = td_obu.clone();
        tu0.extend_from_slice(&seq_obu);
        tu0.extend_from_slice(&obu_bytes(
            ObuType::Frame,
            &make_key_frame_payload(0, true, &[seed_byte]),
        ));
        let mut tu1 = td_obu.clone();
        tu1.extend_from_slice(&obu_bytes(
            ObuType::Frame,
            &make_inter_frame_payload(1, true, true, 1, &[seed_byte + 1]),
        ));
        [tu0, tu1]
    };

    let g0 = make_gop(0x10);
    let g1 = make_gop(0x20);
    let g2 = make_gop(0x30);
    let raw_ivf = build_ivf(
        default_ivf_header(),
        &[
            g0[0].clone(),
            g0[1].clone(),
            g1[0].clone(),
            g1[1].clone(),
            g2[0].clone(),
            g2[1].clone(),
        ],
    );
    let index = scan_ivf_reader(Cursor::new(&raw_ivf)).expect("scan 3-GOP IVF");
    assert_eq!(index.display_frame_count(), 6);
    // Two windows inside GOP 0 deduplicate to 2 frames.
    assert_eq!(index.selected_gop_frames(&[0..=0, 1..=1]), 2);
    // Disjoint windows in GOP 0 and GOP 2 sum to 4 frames.
    assert_eq!(index.selected_gop_frames(&[0..=0, 5..=5]), 4);
    // Window spanning GOP 1 and GOP 2 sums to 4 frames.
    assert_eq!(index.selected_gop_frames(std::slice::from_ref(&(3..=4))), 4);
    // Empty windows sum to 0 frames.
    assert_eq!(index.selected_gop_frames(&[]), 0);
}
