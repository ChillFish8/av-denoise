use crate::bitstream::BitWriter;
use crate::frame_header::{parse_uncompressed_header, rewrite_frame_obu_payload};
use crate::frame_refs::{FrameLocation, FrameType, RefSlot, RefSlots, set_frame_refs};
use crate::grain_params::{FilmGrainParams, write_film_grain_params};
use crate::obu::ObuType;
use crate::seq_header::SequenceHeader;

#[derive(Clone, Copy)]
struct SeqOpts {
    reduced_still: bool,
    decoder_model: bool,
    enable_superres: bool,
    enable_cdef: bool,
    enable_restoration: bool,
    enable_order_hint: bool,
    film_grain_present: bool,
}

impl Default for SeqOpts {
    fn default() -> Self {
        Self {
            reduced_still: false,
            decoder_model: false,
            enable_superres: false,
            enable_cdef: true,
            enable_restoration: true,
            enable_order_hint: true,
            film_grain_present: false,
        }
    }
}

fn build_seq(opts: SeqOpts) -> SequenceHeader {
    let mut writer = BitWriter::new();
    writer.write_bits(0, 3); // profile 0
    writer.write_bool(opts.reduced_still);
    writer.write_bool(opts.reduced_still);

    if opts.reduced_still {
        writer.write_bits(8, 5);
    } else if opts.decoder_model {
        writer.write_bool(true); // timing_info_present_flag
        writer.write_bits(1, 32); // num_units_in_display_tick
        writer.write_bits(24, 32); // time_scale
        writer.write_bool(true); // equal_picture_interval
        writer.write_bits(1, 1); // uvlc(0)
        writer.write_bool(true); // decoder_model_info_present_flag
        writer.write_bits(9, 5); // buffer_delay_length_minus_1 (10 bits)
        writer.write_bits(1, 32); // num_units_in_decoding_tick
        writer.write_bits(7, 5); // buffer_removal_time_length_minus_1 (8 bits)
        writer.write_bits(7, 5); // frame_presentation_time_length_minus_1 (8 bits)
        writer.write_bool(false); // initial_display_delay_present_flag
        writer.write_bits(1, 5); // operating_points_cnt_minus_1 = 1 (2 ops)

        // op 0: idc = 0x0101 (temporal 0, spatial 0 only)
        writer.write_bits(0x0101, 12);
        writer.write_bits(8, 5);
        writer.write_bool(false);
        writer.write_bool(true); // decoder_model_present_for_this_op[0]
        writer.write_bits(0, 10);
        writer.write_bits(0, 10);
        writer.write_bool(false);

        // op 1: idc = 0x0103 (temporal 0 & 1, spatial 0)
        writer.write_bits(0x0103, 12);
        writer.write_bits(8, 5);
        writer.write_bool(false);
        writer.write_bool(true); // decoder_model_present_for_this_op[1]
        writer.write_bits(0, 10);
        writer.write_bits(0, 10);
        writer.write_bool(false);
    } else {
        writer.write_bool(false); // timing_info_present_flag
        writer.write_bool(false); // initial_display_delay_present_flag
        writer.write_bits(0, 5);
        writer.write_bits(0, 12);
        writer.write_bits(8, 5);
        writer.write_bool(false);
    }

    writer.write_bits(7, 4); // 8-bit width
    writer.write_bits(7, 4); // 8-bit height
    writer.write_bits(63, 8); // max 64
    writer.write_bits(63, 8); // max 64

    if !opts.reduced_still {
        writer.write_bool(false); // frame_id_numbers_present_flag
    }
    writer.write_bool(false); // use_128x128_superblock (64x64)
    writer.write_bool(false); // enable_filter_intra
    writer.write_bool(false); // enable_intra_edge_filter
    if !opts.reduced_still {
        writer.write_bool(false); // enable_interintra_compound
        writer.write_bool(false); // enable_masked_compound
        writer.write_bool(false); // enable_warped_motion
        writer.write_bool(false); // enable_dual_filter
        writer.write_bool(opts.enable_order_hint);
        if opts.enable_order_hint {
            writer.write_bool(false); // enable_jnt_comp
            writer.write_bool(false); // enable_ref_frame_mvs
        }
        writer.write_bool(true); // seq_choose_screen_content_tools
        writer.write_bool(true); // seq_choose_integer_mv
        if opts.enable_order_hint {
            writer.write_bits(6, 3); // 7-bit order_hint
        }
    }
    writer.write_bool(opts.enable_superres);
    writer.write_bool(opts.enable_cdef);
    writer.write_bool(opts.enable_restoration);

    // color_config: 8-bit 4:2:0 limited range
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bits(0, 2);
    writer.write_bool(false);

    writer.write_bool(opts.film_grain_present);
    writer.write_trailing_bits();
    SequenceHeader::parse(&writer.into_bytes()).expect("valid test sequence header")
}

/// Writes minimal tile_info (64x64 frame, 1x1 tile) + quantization + segmentation + delta_q/lf +
/// loop_filter + cdef + lr + tx_mode + reduced_tx_set.
fn write_minimal_intra_body(
    writer: &mut BitWriter,
    seq: &SequenceHeader,
    base_q_idx: u32,
    seg_alt_q: Option<i32>,
) {
    // tile_info: 64x64 -> 1x1 64x64 SB -> uniform=1, no increments, 0 context bits
    writer.write_bool(true);

    // quantization_params
    writer.write_bits(base_q_idx, 8);
    writer.write_bool(false); // delta_q_y_dc
    writer.write_bool(false); // delta_q_u_dc
    writer.write_bool(false); // delta_q_u_ac
    writer.write_bool(false); // using_qmatrix

    // segmentation_params
    if let Some(alt_q) = seg_alt_q {
        writer.write_bool(true); // segmentation_enabled
        // primary_ref_frame == 7 on intra -> update_map/update_data implicit
        for _seg_id in 0..8 {
            // feature 0 (SEG_LVL_ALT_Q) enabled with signed 9-bit value
            writer.write_bool(true);
            let encoded = (alt_q & 0x1FF) as u32;
            writer.write_bits(encoded, 9);
            for _feat in 1..8 {
                writer.write_bool(false);
            }
        }
    } else {
        writer.write_bool(false);
    }

    // delta_q_params
    if base_q_idx > 0 {
        writer.write_bool(false); // delta_q_present
    }

    let coded_lossless = if let Some(alt_q) = seg_alt_q {
        (base_q_idx as i32 + alt_q).clamp(0, 255) == 0
    } else {
        base_q_idx == 0
    };

    if !coded_lossless {
        // loop_filter_params
        writer.write_bits(0, 6);
        writer.write_bits(0, 6);
        writer.write_bits(0, 3);
        writer.write_bool(false);

        // cdef_params
        if seq.enable_cdef {
            writer.write_bits(0, 2);
            writer.write_bits(0, 2); // cdef_bits = 0 -> 1 entry
            writer.write_bits(0, 4);
            writer.write_bits(0, 2);
            writer.write_bits(0, 4);
            writer.write_bits(0, 2);
        }

        // lr_params
        if seq.enable_restoration {
            writer.write_bits(0, 2); // Y none
            writer.write_bits(0, 2); // U none
            writer.write_bits(0, 2); // V none
        }

        // tx_mode
        writer.write_bool(false);
    }

    // reduced_tx_set
    writer.write_bool(false);
}

#[test]
fn reduced_still_picture_header_parses_directly_to_film_grain() {
    let seq = build_seq(SeqOpts {
        reduced_still: true,
        film_grain_present: false,
        ..Default::default()
    });
    let mut writer = BitWriter::new();
    // frame_size (no override -> uses max 64x64), render_size (render_and_frame_size_different = 0)
    writer.write_bool(false);
    write_minimal_intra_body(&mut writer, &seq, 100, None);
    let expected_fg_bit = writer.bit_len();
    writer.write_trailing_bits();
    let payload = writer.into_bytes();

    let refs = RefSlots::new();
    let parsed = parse_uncompressed_header(
        &payload,
        &seq,
        &refs,
        0,
        0,
        FrameLocation {
            tu_idx: 0,
            obu_idx: 0,
        },
    )
    .expect("reduced_still_picture_header parse");

    assert_eq!(parsed.frame_type, FrameType::Key);
    assert!(parsed.show_frame);
    assert_eq!(parsed.refresh_frame_flags, 0xFF);
    assert!(parsed.has_film_grain_slot);
    assert_eq!(parsed.fg_start_bit, expected_fg_bit);
    assert_eq!(parsed.fg_end_bit, expected_fg_bit);
}

#[test]
fn show_existing_frame_has_no_grain_slot_and_keyframe_refreshes_all_slots() {
    let seq = build_seq(SeqOpts::default());
    let mut refs = RefSlots::new();

    // Populate slot 2 with a Key frame.
    let mut kw = BitWriter::new();
    kw.write_bool(false); // show_existing_frame
    kw.write_bits(0, 2); // KEY_FRAME
    kw.write_bool(false); // show_frame = 0
    kw.write_bool(true); // showable_frame = 1
    kw.write_bool(false); // error_resilient_mode
    kw.write_bool(false); // disable_cdf_update
    kw.write_bool(false); // allow_screen_content_tools
    kw.write_bool(false); // frame_size_override_flag
    kw.write_bits(5, 7); // order_hint = 5
    kw.write_bits(1 << 2, 8); // refresh slot 2 only
    kw.write_bool(false); // render_and_frame_size_different
    kw.write_bool(false); // disable_frame_end_update_cdf
    write_minimal_intra_body(&mut kw, &seq, 100, None);
    kw.write_trailing_bits();

    let key_parsed = parse_uncompressed_header(
        &kw.into_bytes(),
        &seq,
        &refs,
        0,
        0,
        FrameLocation {
            tu_idx: 0,
            obu_idx: 0,
        },
    )
    .expect("invisible keyframe");
    refs.refresh(
        key_parsed.refresh_frame_flags,
        key_parsed.next_slot_state.as_ref().expect("slot state"),
    );

    // Now parse show_existing_frame pointing to slot 2.
    let mut sw = BitWriter::new();
    sw.write_bool(true); // show_existing_frame = 1
    sw.write_bits(2, 3); // frame_to_show_map_idx = 2
    sw.write_trailing_bits();

    let show_parsed = parse_uncompressed_header(
        &sw.into_bytes(),
        &seq,
        &refs,
        0,
        0,
        FrameLocation {
            tu_idx: 1,
            obu_idx: 0,
        },
    )
    .expect("show_existing_frame");
    assert!(show_parsed.show_existing_frame);
    assert_eq!(show_parsed.frame_to_show_map_idx, Some(2));
    assert!(!show_parsed.has_film_grain_slot);
    assert_eq!(show_parsed.refresh_frame_flags, 0xFF);

    refs.refresh_all_from(2);
    for slot_idx in 0..8 {
        assert_eq!(
            refs.slot(slot_idx).order_hint,
            5,
            "slot {slot_idx} must inherit keyframe state"
        );
    }
}

#[test]
fn inter_frame_short_signaling_set_frame_refs_and_skip_mode() {
    let seq = build_seq(SeqOpts::default());
    let mut refs = RefSlots::new();

    // Seed slot 0 (order_hint 0) and slot 1 (order_hint 4) as valid key/inter frames.
    for &(slot_idx, oh) in &[(0u8, 0u32), (1u8, 4u32)] {
        let mut kw = BitWriter::new();
        kw.write_bool(false);
        kw.write_bits(0, 2); // KEY
        kw.write_bool(false);
        kw.write_bool(true);
        kw.write_bool(false);
        kw.write_bool(false);
        kw.write_bool(false);
        kw.write_bool(false);
        kw.write_bits(oh, 7);
        kw.write_bits(1 << slot_idx, 8);
        kw.write_bool(false);
        kw.write_bool(false);
        write_minimal_intra_body(&mut kw, &seq, 100, None);
        kw.write_trailing_bits();
        let p = parse_uncompressed_header(
            &kw.into_bytes(),
            &seq,
            &refs,
            0,
            0,
            FrameLocation {
                tu_idx: usize::from(slot_idx),
                obu_idx: 0,
            },
        )
        .expect("seed slot");
        refs.refresh(p.refresh_frame_flags, p.next_slot_state.as_ref().unwrap());
    }

    // Inter frame at order_hint = 2 with frame_refs_short_signaling = 1, last=0, gold=0,
    // reference_select = 1 -> forward=slot 0 (oh=0), backward=slot 1 (oh=4) -> skip_mode_allowed = true!
    let mut iw = BitWriter::new();
    iw.write_bool(false); // show_existing_frame
    iw.write_bits(1, 2); // INTER_FRAME
    iw.write_bool(true); // show_frame
    iw.write_bool(false); // error_resilient_mode
    iw.write_bool(false); // disable_cdf_update
    iw.write_bool(false); // allow_screen_content_tools
    iw.write_bool(false); // frame_size_override_flag
    iw.write_bits(2, 7); // order_hint = 2
    iw.write_bits(7, 3); // primary_ref_frame = NONE
    iw.write_bits(1 << 2, 8); // refresh_frame_flags
    iw.write_bool(true); // frame_refs_short_signaling = 1
    iw.write_bits(0, 3); // last_frame_idx = 0
    iw.write_bits(0, 3); // gold_frame_idx = 0
    iw.write_bool(false); // render_and_frame_size_different
    iw.write_bool(false); // allow_high_precision_mv
    iw.write_bool(true); // is_filter_switchable
    iw.write_bool(false); // is_motion_mode_switchable
    iw.write_bool(false); // disable_frame_end_update_cdf
    // tile_info + quant + seg + delta_q + lf + cdef + lr + tx_mode
    iw.write_bool(true); // uniform tile
    iw.write_bits(100, 8); // base_q_idx
    iw.write_bool(false); // y_dc
    iw.write_bool(false); // u_dc
    iw.write_bool(false); // u_ac
    iw.write_bool(false); // qmatrix
    iw.write_bool(false); // seg_enabled
    iw.write_bool(false); // delta_q_present
    iw.write_bits(0, 6); // lf0
    iw.write_bits(0, 6); // lf1
    iw.write_bits(0, 3); // sharpness
    iw.write_bool(false); // lf_delta_enabled
    iw.write_bits(0, 2); // cdef damping
    iw.write_bits(0, 2); // cdef_bits
    iw.write_bits(0, 4);
    iw.write_bits(0, 2);
    iw.write_bits(0, 4);
    iw.write_bits(0, 2);
    iw.write_bits(0, 2); // lr y
    iw.write_bits(0, 2); // lr u
    iw.write_bits(0, 2); // lr v
    iw.write_bool(false); // tx_mode_select
    iw.write_bool(true); // reference_select = 1 (compound)
    iw.write_bool(true); // skip_mode_present (must be read because skip_mode_allowed == true!)
    iw.write_bool(false); // reduced_tx_set
    // global_motion_params: 7 refs, all is_global = 0
    for _ in 0..7 {
        iw.write_bool(false);
    }
    let expected_fg_bit = iw.bit_len();
    iw.write_trailing_bits();

    let parsed = parse_uncompressed_header(
        &iw.into_bytes(),
        &seq,
        &refs,
        0,
        0,
        FrameLocation {
            tu_idx: 2,
            obu_idx: 0,
        },
    )
    .expect("inter frame with short signaling + skip_mode");
    assert_eq!(parsed.fg_start_bit, expected_fg_bit);
}

#[test]
fn inherited_segmentation_alt_q_drives_coded_lossless_and_all_lossless() {
    let seq = build_seq(SeqOpts {
        enable_superres: true,
        ..Default::default()
    });
    let mut refs = RefSlots::new();

    // Frame 0 (Key): base_q_idx = 10, SEG_LVL_ALT_Q = -10 on all 8 segments -> CodedLossless!
    let mut kw = BitWriter::new();
    kw.write_bool(false); // show_existing_frame
    kw.write_bits(0, 2); // KEY
    kw.write_bool(true); // show_frame
    kw.write_bool(false); // disable_cdf_update
    kw.write_bool(false); // allow_screen_content_tools
    kw.write_bool(false); // frame_size_override_flag
    kw.write_bits(0, 7); // order_hint
    kw.write_bool(false); // use_superres = 0
    kw.write_bool(false); // render_and_frame_size_different
    kw.write_bool(false); // disable_frame_end_update_cdf
    write_minimal_intra_body(&mut kw, &seq, 10, Some(-10));
    let key_fg_bit = kw.bit_len();
    kw.write_trailing_bits();

    let key_parsed = parse_uncompressed_header(
        &kw.into_bytes(),
        &seq,
        &refs,
        0,
        0,
        FrameLocation {
            tu_idx: 0,
            obu_idx: 0,
        },
    )
    .expect("frame 0 coded lossless");
    assert_eq!(key_parsed.fg_start_bit, key_fg_bit);
    refs.refresh(
        key_parsed.refresh_frame_flags,
        key_parsed.next_slot_state.as_ref().unwrap(),
    );

    // Frame 1 (Inter): base_q_idx = 10, inherits segmentation from primary_ref_frame = 0
    // (update_data = 0) -> CodedLossless == true, BUT use_superres = 1 -> AllLossless == false,
    // so loop_filter/cdef/tx_mode are SKIPPED while lr_params IS parsed!
    let mut iw = BitWriter::new();
    iw.write_bool(false); // show_existing_frame
    iw.write_bits(1, 2); // INTER
    iw.write_bool(true); // show_frame
    iw.write_bool(false); // error_resilient_mode
    iw.write_bool(false); // disable_cdf_update
    iw.write_bool(false); // allow_screen_content_tools
    iw.write_bool(false); // frame_size_override_flag
    iw.write_bits(1, 7); // order_hint
    iw.write_bits(0, 3); // primary_ref_frame = 0 (points to ref_frame_idx[0] = slot 0)
    iw.write_bits(1, 8); // refresh_frame_flags
    iw.write_bool(false); // frame_refs_short_signaling
    for _ in 0..7 {
        iw.write_bits(0, 3); // all ref_frame_idx = 0
    }
    // superres_params: use_superres = 1, coded_denom = 0 -> denom = 9 -> FrameWidth < UpscaledWidth
    iw.write_bool(true);
    iw.write_bits(0, 3);
    iw.write_bool(false); // render_and_frame_size_different
    iw.write_bool(false); // allow_high_precision_mv
    iw.write_bool(true); // is_filter_switchable
    iw.write_bool(false); // is_motion_mode_switchable
    iw.write_bool(false); // disable_frame_end_update_cdf
    // tile_info (uniform)
    iw.write_bool(true);
    // quantization_params: base_q_idx = 10, all delta_q = 0
    iw.write_bits(10, 8);
    iw.write_bool(false);
    iw.write_bool(false);
    iw.write_bool(false);
    iw.write_bool(false);
    // segmentation_params: enabled = 1, update_map = 0, update_data = 0 (inherits!)
    iw.write_bool(true);
    iw.write_bool(false);
    iw.write_bool(false);
    // delta_q_params
    iw.write_bool(false);
    // loop_filter_params & cdef_params SKIPPED (CodedLossless == true)
    // lr_params PRESENT (AllLossless == false because superres shrunk FrameWidth!)
    iw.write_bits(0, 2); // Y none
    iw.write_bits(0, 2); // U none
    iw.write_bits(0, 2); // V none
    // tx_mode SKIPPED (CodedLossless == true)
    iw.write_bool(false); // reference_select
    iw.write_bool(false); // reduced_tx_set
    for _ in 0..7 {
        iw.write_bool(false); // global_motion_params
    }
    let expected_fg_bit = iw.bit_len();
    iw.write_trailing_bits();

    let inter_parsed = parse_uncompressed_header(
        &iw.into_bytes(),
        &seq,
        &refs,
        0,
        0,
        FrameLocation {
            tu_idx: 1,
            obu_idx: 0,
        },
    )
    .expect("frame 1 inherited segmentation");
    assert_eq!(inter_parsed.fg_start_bit, expected_fg_bit);
    assert_eq!(inter_parsed.upscaled_width, 64);
}

#[test]
fn buffer_removal_time_op_point_gating() {
    let seq = build_seq(SeqOpts {
        decoder_model: true,
        ..Default::default()
    });
    let refs = RefSlots::new();

    // Frame at temporal_id = 1, spatial_id = 0:
    // op 0 (idc = 0x0101) excludes temporal_id 1; op 1 (idc = 0x0103) includes temporal_id 1.
    // So ONLY 1 buffer_removal_time (8 bits) should be read!
    let mut writer = BitWriter::new();
    writer.write_bool(false); // show_existing_frame
    writer.write_bits(0, 2); // KEY
    writer.write_bool(true); // show_frame
    writer.write_bool(false); // disable_cdf_update
    writer.write_bool(false); // allow_screen_content_tools
    writer.write_bool(false); // frame_size_override_flag
    writer.write_bits(0, 7); // order_hint
    writer.write_bool(true); // buffer_removal_time_present_flag = 1
    writer.write_bits(0x55, 8); // buffer_removal_time[1] ONLY
    writer.write_bool(false); // render_and_frame_size_different
    writer.write_bool(false); // disable_frame_end_update_cdf
    write_minimal_intra_body(&mut writer, &seq, 100, None);
    let expected_fg_bit = writer.bit_len();
    writer.write_trailing_bits();

    let parsed = parse_uncompressed_header(
        &writer.into_bytes(),
        &seq,
        &refs,
        1,
        0,
        FrameLocation {
            tu_idx: 0,
            obu_idx: 0,
        },
    )
    .expect("buffer_removal_time op-point gating");
    assert_eq!(parsed.fg_start_bit, expected_fg_bit);
}

#[test]
fn obu_frame_rewrite_preserves_tile_bytes_verbatim_across_bit_shifts() {
    let seq = build_seq(SeqOpts {
        film_grain_present: true,
        ..Default::default()
    });
    let refs = RefSlots::new();
    let tile_bytes = [0xDEu8, 0xAD, 0xBE, 0xEF, 0x01, 0x23, 0x45];

    let new_params = FilmGrainParams {
        seed: 0x1337,
        ar_coeff_lag: 3,
        ar_shift: 7,
        scaling_shift: 9,
        grain_scale_shift: 1,
        overlap_flag: true,
        luma_points: vec![(0, 12), (64, 18), (128, 22), (192, 16), (255, 10)],
        luma_ar_coeffs: vec![3; 24],
        chroma: None,
    };

    // Build an OBU_FRAME with apply_grain = 0 (1 bit), followed by byte_alignment + tile_bytes.
    let mut writer = BitWriter::new();
    writer.write_bool(false); // show_existing_frame
    writer.write_bits(0, 2); // KEY
    writer.write_bool(true); // show_frame
    writer.write_bool(false); // disable_cdf_update
    writer.write_bool(false); // allow_screen_content_tools
    writer.write_bool(false); // frame_size_override_flag
    writer.write_bits(0, 7); // order_hint
    writer.write_bool(false); // render_and_frame_size_different
    writer.write_bool(false); // disable_frame_end_update_cdf
    write_minimal_intra_body(&mut writer, &seq, 100, None);
    write_film_grain_params(&mut writer, None, &seq, false); // 1 bit (apply_grain=0)
    writer.write_byte_alignment();
    let mut orig_payload = writer.into_bytes();
    orig_payload.extend_from_slice(&tile_bytes);

    let parsed = parse_uncompressed_header(
        &orig_payload,
        &seq,
        &refs,
        0,
        0,
        FrameLocation {
            tu_idx: 0,
            obu_idx: 0,
        },
    )
    .expect("parse OBU_FRAME");

    let rewritten =
        rewrite_frame_obu_payload(ObuType::Frame, &orig_payload, &parsed, &seq, Some(&new_params));

    // Re-parse rewritten OBU_FRAME and check tile bytes start immediately after byte_alignment().
    let reparsed = parse_uncompressed_header(
        &rewritten,
        &seq,
        &refs,
        0,
        0,
        FrameLocation {
            tu_idx: 0,
            obu_idx: 0,
        },
    )
    .expect("reparse rewritten OBU_FRAME");
    let tile_start = reparsed.fg_end_bit.div_ceil(8);
    assert_eq!(
        &rewritten[tile_start..],
        &tile_bytes,
        "OBU_FRAME tile bytes must be preserved verbatim after byte_alignment"
    );
}

#[test]
fn obu_frame_header_rewrite_uses_trailing_bits_and_unshown_nonshowable_copies_verbatim() {
    let seq = build_seq(SeqOpts {
        film_grain_present: false,
        ..Default::default()
    });
    let refs = RefSlots::new();

    // Case 1: OBU_FRAME_HEADER with show_frame = 1 -> rewritten with apply_grain = 0 + trailing_bits.
    let mut writer = BitWriter::new();
    writer.write_bool(false);
    writer.write_bits(0, 2); // KEY
    writer.write_bool(true); // show_frame
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bits(0, 7);
    writer.write_bool(false);
    writer.write_bool(false);
    write_minimal_intra_body(&mut writer, &seq, 100, None);
    writer.write_trailing_bits();
    let orig = writer.into_bytes();

    let parsed = parse_uncompressed_header(
        &orig,
        &seq,
        &refs,
        0,
        0,
        FrameLocation {
            tu_idx: 0,
            obu_idx: 0,
        },
    )
    .expect("parse OBU_FRAME_HEADER");
    let rewritten = rewrite_frame_obu_payload(ObuType::FrameHeader, &orig, &parsed, &seq, None);

    // Verify the final byte contains a trailing `1` bit (trailing_bits() invariant).
    let last_byte = *rewritten.last().expect("non-empty rewritten header");
    assert_ne!(
        last_byte, 0,
        "OBU_FRAME_HEADER must end with a non-zero trailing_bits byte"
    );
    let trailing_zeros = last_byte.trailing_zeros();
    let expected_total_bits = parsed.fg_start_bit + 1 + 1; // + apply_grain(0) + trailing 1-bit
    let actual_1_bit_pos = (rewritten.len() * 8) - (trailing_zeros as usize);
    assert_eq!(
        actual_1_bit_pos, expected_total_bits,
        "trailing_bits 1-bit must sit immediately after film_grain_params"
    );

    // Case 2: show_frame = 0 && showable_frame = 0 -> copied verbatim even when FGS is enabled.
    let mut w2 = BitWriter::new();
    w2.write_bool(false);
    w2.write_bits(0, 2); // KEY
    w2.write_bool(false); // show_frame = 0
    w2.write_bool(false); // showable_frame = 0
    w2.write_bool(false); // error_resilient_mode
    w2.write_bool(false);
    w2.write_bool(false);
    w2.write_bool(false);
    w2.write_bits(0, 7);
    w2.write_bits(1, 8); // refresh_frame_flags
    w2.write_bool(false);
    w2.write_bool(false);
    write_minimal_intra_body(&mut w2, &seq, 100, None);
    w2.write_trailing_bits();
    let orig_unshown = w2.into_bytes();

    let parsed_unshown = parse_uncompressed_header(
        &orig_unshown,
        &seq,
        &refs,
        0,
        0,
        FrameLocation {
            tu_idx: 1,
            obu_idx: 0,
        },
    )
    .expect("parse unshown non-showable frame");
    assert!(!parsed_unshown.has_film_grain_slot);
    let rewritten_unshown =
        rewrite_frame_obu_payload(ObuType::FrameHeader, &orig_unshown, &parsed_unshown, &seq, None);
    assert_eq!(
        rewritten_unshown, orig_unshown,
        "show_frame=0 && showable_frame=0 must be copied verbatim"
    );
}

#[test]
fn non_uniform_tiles_with_min_log2_tiles_positive_uses_av1_max_tile_area_sb() {
    // Build a 4096x2560 sequence header (64x64 SBs -> sb_cols = 64, sb_rows = 40,
    // sb_rows * sb_cols = 2560 > max_tile_area_sb = 2304 -> min_log2_tiles = 1).
    let mut sw = BitWriter::new();
    sw.write_bits(0, 3); // profile 0
    sw.write_bool(false);
    sw.write_bool(false);
    sw.write_bool(false); // timing_info_present_flag
    sw.write_bool(false); // initial_display_delay_present_flag
    sw.write_bits(0, 5);
    sw.write_bits(0, 12);
    sw.write_bits(8, 5);
    sw.write_bool(false);
    sw.write_bits(11, 4); // 12-bit width
    sw.write_bits(11, 4); // 12-bit height
    sw.write_bits(4095, 12); // 4096
    sw.write_bits(2559, 12); // 2560
    sw.write_bool(false); // frame_id_numbers_present_flag
    sw.write_bool(false); // use_128x128_superblock = 0 (64x64)
    sw.write_bool(false);
    sw.write_bool(false);
    sw.write_bool(false);
    sw.write_bool(false);
    sw.write_bool(false);
    sw.write_bool(false);
    sw.write_bool(false); // enable_order_hint
    sw.write_bool(true);
    sw.write_bool(true);
    sw.write_bool(false); // enable_superres
    sw.write_bool(false); // enable_cdef
    sw.write_bool(false); // enable_restoration
    // color_config: 8-bit 4:2:0 limited
    sw.write_bool(false);
    sw.write_bool(false);
    sw.write_bool(false);
    sw.write_bool(false);
    sw.write_bits(0, 2);
    sw.write_bool(false);
    sw.write_bool(false); // film_grain_params_present
    sw.write_trailing_bits();
    let seq = SequenceHeader::parse(&sw.into_bytes()).expect("4K+ seq header");

    let mut writer = BitWriter::new();
    writer.write_bool(false); // show_existing_frame
    writer.write_bits(0, 2); // KEY_FRAME
    writer.write_bool(true); // show_frame
    writer.write_bool(false); // disable_cdf_update
    writer.write_bool(false); // allow_screen_content_tools
    writer.write_bool(false); // frame_size_override_flag
    writer.write_bool(false); // render_and_frame_size_different
    writer.write_bool(false); // disable_frame_end_update_cdf

    // Non-uniform tile_info:
    // Col 0: max_width = min(64, 64) = 64, size_sb = 32 -> ns(64) value 31 (6 bits: 011111)
    // Col 1: max_width = min(32, 64) = 32, size_sb = 32 -> ns(32) value 31 (5 bits: 11111)
    // widest_tile_sb = 32, tile_cols = 2, tile_cols_log2 = 1.
    // AV1 §5.9.15: maxTileAreaSb = (40 * 64) >> (1 + 1) = 640 -> maxTileHeightSb = 640 / 32 = 20.
    // Row 0: max_height = min(40, 20) = 20 -> ns(20) for value 19 (size_sb = 20):
    //   w = 5, m = 32 - 20 = 12; v = 19 >= 12 -> encode (19 + 12) = 31 in 5 bits (11111).
    // Row 1: max_height = min(20, 20) = 20 -> ns(20) for value 19 (size_sb = 20): 5 bits (11111).
    // tile_rows = 2, tile_rows_log2 = 1.
    writer.write_bool(false); // uniform_tile_spacing_flag = 0
    writer.write_bits(31, 6); // col 0: ns(64) = 31 -> 32 SBs
    writer.write_bits(31, 5); // col 1: ns(32) = 31 -> 32 SBs
    writer.write_bits(31, 5); // row 0: ns(20) = 19 -> 20 SBs
    writer.write_bits(31, 5); // row 1: ns(20) = 19 -> 20 SBs
    writer.write_bits(0, 2); // context_update_tile_id (tile_rows_log2 + tile_cols_log2 = 2 bits)
    writer.write_bits(0, 2); // tile_size_bytes_minus_1

    // quantization + seg + delta_q + lf + tx_mode + reduced_tx_set
    writer.write_bits(100, 8);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false);
    writer.write_bool(false); // seg
    writer.write_bool(false); // delta_q
    writer.write_bits(0, 6);
    writer.write_bits(0, 6);
    writer.write_bits(0, 3);
    writer.write_bool(false);
    writer.write_bool(false); // tx_mode
    writer.write_bool(false); // reduced_tx_set
    let expected_fg_bit = writer.bit_len();
    writer.write_trailing_bits();

    let refs = RefSlots::new();
    let parsed = parse_uncompressed_header(
        &writer.into_bytes(),
        &seq,
        &refs,
        0,
        0,
        FrameLocation {
            tu_idx: 0,
            obu_idx: 0,
        },
    )
    .expect("parse 4K+ non-uniform tile frame");
    assert_eq!(
        parsed.fg_start_bit, expected_fg_bit,
        "non-uniform tile_info must use AV1 §5.9.15 maxTileAreaSb formula"
    );
}

#[test]
fn set_frame_refs_breaks_order_hint_ties_to_higher_slot_index() {
    let seq = build_seq(SeqOpts::default());
    let mut refs = RefSlots::new();

    // Refresh all 8 slots with identical order_hint = 0 (exact state after a keyframe).
    let slot = RefSlot {
        valid: true,
        order_hint: 0,
        ..RefSlot::default()
    };
    refs.refresh(0xFF, &slot);

    // Current frame has order_hint = 1 (all 8 slots are forward with equal shifted hint).
    // AV1 §7.8 find_latest_forward uses `>=`, so ties break to the highest unused slot index.
    let ref_order_hint = [0u32; 8];
    let assigned = set_frame_refs(&seq, &ref_order_hint, 1, 0, 0);
    assert_eq!(assigned[0], 0, "LAST_FRAME");
    assert_eq!(assigned[3], 0, "GOLDEN_FRAME");
    assert_eq!(assigned[1], 7, "LAST2_FRAME must break tie to slot 7");
    assert_eq!(assigned[2], 6, "LAST3_FRAME must break tie to slot 6");
    assert_eq!(assigned[4], 5, "BWDREF_FRAME must break tie to slot 5");
    assert_eq!(assigned[5], 4, "ALTREF2_FRAME must break tie to slot 4");
    assert_eq!(assigned[6], 3, "ALTREF_FRAME must break tie to slot 3");

    // Current frame has order_hint = 0 (all 8 slots are backward with equal shifted hint == curFrameHint).
    // find_latest_backward uses `>=` (picks slot 7), while find_earliest_backward uses `<` (picks slot 1, then 2).
    let assigned_bwd = set_frame_refs(&seq, &ref_order_hint, 0, 0, 0);
    assert_eq!(
        assigned_bwd[6], 7,
        "ALTREF_FRAME (latest_backward) must break tie to slot 7"
    );
    assert_eq!(
        assigned_bwd[4], 1,
        "BWDREF_FRAME (earliest_backward) must break tie to lowest slot 1"
    );
    assert_eq!(
        assigned_bwd[5], 2,
        "ALTREF2_FRAME (earliest_backward) must break tie to next lowest slot 2"
    );
}
