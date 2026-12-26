mod params;

use self::params::{
    get_qindex,
    parse_cdef_params,
    parse_global_motion_params,
    parse_loop_filter_params,
    parse_lr_params,
    parse_quantization_params,
    parse_segmentation_params,
    parse_skip_mode_params,
    parse_tile_info,
};
use crate::bitstream::{BitReader, BitWriter};
use crate::error::Av1FgsError;
use crate::frame_refs::{
    FrameLocation,
    FrameType,
    NUM_REF_FRAMES,
    PRIMARY_REF_NONE,
    REFS_PER_FRAME,
    RefSlot,
    RefSlots,
    identity_gm_params,
    set_frame_refs,
};
use crate::grain_params::{FilmGrainParams, parse_film_grain_params, write_film_grain_params};
use crate::obu::ObuType;
use crate::seq_header::SequenceHeader;

const SUPERRES_DENOM_BITS: u8 = 3;
const SUPERRES_DENOM_MIN: u32 = 9;
const SUPERRES_NUM: u32 = 8;

/// Parsed metadata and bit offsets for an AV1 `uncompressed_header()`.
#[derive(Debug, Clone)]
pub(crate) struct ParsedFrameHeader {
    pub(crate) frame_type: FrameType,
    pub(crate) show_existing_frame: bool,
    pub(crate) frame_to_show_map_idx: Option<usize>,
    pub(crate) show_frame: bool,
    pub(crate) refresh_frame_flags: u8,
    pub(crate) upscaled_width: u32,
    pub(crate) frame_height: u32,
    /// `true` iff AV1 syntax includes `film_grain_params()` when `film_grain_params_present == 1`.
    pub(crate) has_film_grain_slot: bool,
    /// Bit offset immediately before `film_grain_params()` (or end of header if none).
    pub(crate) fg_start_bit: usize,
    /// Bit offset immediately after existing `film_grain_params()` (equals `fg_start_bit` if none).
    pub(crate) fg_end_bit: usize,
    /// Slot state to write into `RefSlots` for bits set in `refresh_frame_flags`.
    pub(crate) next_slot_state: Option<RefSlot>,
}

/// Parses AV1 §5.9.2 `uncompressed_header()` through `film_grain_params()` at exact bit precision.
pub(crate) fn parse_uncompressed_header(
    payload: &[u8],
    seq: &SequenceHeader,
    refs: &RefSlots,
    temporal_id: u8,
    spatial_id: u8,
    location: FrameLocation,
) -> Result<ParsedFrameHeader, Av1FgsError> {
    let mut reader = BitReader::new(payload);
    let id_len = if seq.frame_id_numbers_present_flag {
        seq.additional_frame_id_length_minus_1 + seq.delta_frame_id_length_minus_2 + 3
    } else {
        0
    };

    let frame_type: FrameType;
    let show_frame: bool;
    let showable_frame: bool;
    let error_resilient_mode: bool;
    let disable_cdf_update: bool;
    let mut current_frame_id = 0u32;
    let frame_size_override_flag: bool;
    let order_hint: u32;
    let primary_ref_frame: usize;
    let refresh_frame_flags: u8;
    let mut ref_order_hint = [0u32; NUM_REF_FRAMES];
    for (i, oh) in ref_order_hint.iter_mut().enumerate() {
        *oh = refs.slot(i).order_hint;
    }

    let mut ref_frame_idx = [0usize; REFS_PER_FRAME];
    let frame_width: u32;
    let frame_height: u32;
    let upscaled_width: u32;
    let render_width: u32;
    let render_height: u32;
    let allow_intrabc: bool;
    let mut allow_high_precision_mv = false;

    if seq.reduced_still_picture_header {
        frame_type = FrameType::Key;
        show_frame = true;
        showable_frame = false;
        error_resilient_mode = true;
        disable_cdf_update = false;
        frame_size_override_flag = false;
        order_hint = 0;
        primary_ref_frame = PRIMARY_REF_NONE;
        refresh_frame_flags = 0xFF;

        let (fw, fh, uw) = parse_frame_size(&mut reader, seq, frame_size_override_flag)?;
        let (rw, rh) = parse_render_size(&mut reader, uw, fh)?;
        frame_width = fw;
        frame_height = fh;
        upscaled_width = uw;
        render_width = rw;
        render_height = rh;
        allow_intrabc = false;
    } else {
        let show_existing_frame = reader.read_bool()?;
        if show_existing_frame {
            let map_idx = reader.read_bits(3)? as usize;
            if seq.decoder_model_info_present_flag && !seq.equal_picture_interval {
                let _frame_presentation_time =
                    reader.read_bits(seq.frame_presentation_time_length_minus_1 + 1)?;
            }

            if seq.frame_id_numbers_present_flag {
                let _display_frame_id = reader.read_bits(id_len)?;
            }

            let target = refs.slot(map_idx);
            let rf_flags = if target.frame_type == FrameType::Key {
                0xFF
            } else {
                0
            };
            let pos = reader.bit_pos();
            return Ok(ParsedFrameHeader {
                frame_type: target.frame_type,
                show_existing_frame: true,
                frame_to_show_map_idx: Some(map_idx),
                show_frame: true,
                refresh_frame_flags: rf_flags,
                upscaled_width: target.upscaled_width,
                frame_height: target.height,
                has_film_grain_slot: false,
                fg_start_bit: pos,
                fg_end_bit: pos,
                next_slot_state: None,
            });
        }

        frame_type = FrameType::from_u32(reader.read_bits(2)?);
        let frame_is_intra = frame_type.is_intra();
        show_frame = reader.read_bool()?;
        if show_frame && seq.decoder_model_info_present_flag && !seq.equal_picture_interval {
            let _frame_presentation_time =
                reader.read_bits(seq.frame_presentation_time_length_minus_1 + 1)?;
        }

        showable_frame = if show_frame {
            frame_type != FrameType::Key
        } else {
            reader.read_bool()?
        };

        error_resilient_mode =
            if frame_type == FrameType::Switch || (frame_type == FrameType::Key && show_frame) {
                true
            } else {
                reader.read_bool()?
            };

        disable_cdf_update = reader.read_bool()?;
        let (allow_screen_content_tools, force_integer_mv) =
            read_screen_content_mv_flags(&mut reader, seq, frame_is_intra)?;

        if seq.frame_id_numbers_present_flag {
            current_frame_id = reader.read_bits(id_len)?;
        }

        frame_size_override_flag = if frame_type == FrameType::Switch {
            true
        } else {
            reader.read_bool()?
        };

        order_hint = if seq.order_hint_bits > 0 {
            reader.read_bits(seq.order_hint_bits)?
        } else {
            0
        };

        primary_ref_frame = if frame_is_intra || error_resilient_mode {
            PRIMARY_REF_NONE
        } else {
            reader.read_bits(3)? as usize
        };

        if seq.decoder_model_info_present_flag && reader.read_bool()? {
            for op_num in 0..=usize::from(seq.operating_points_cnt_minus_1) {
                if seq.decoder_model_present_for_this_op[op_num] {
                    let op_pt_idc = seq.operating_point_idc[op_num];
                    let in_temporal = ((op_pt_idc >> temporal_id) & 1) != 0;
                    let in_spatial = ((op_pt_idc >> (spatial_id + 8)) & 1) != 0;
                    if op_pt_idc == 0 || (in_temporal && in_spatial) {
                        let _buffer_removal_time =
                            reader.read_bits(seq.buffer_removal_time_length_minus_1 + 1)?;
                    }
                }
            }
        }

        refresh_frame_flags =
            if frame_type == FrameType::Switch || (frame_type == FrameType::Key && show_frame) {
                0xFF
            } else {
                reader.read_bits(8)? as u8
            };

        if (!frame_is_intra || refresh_frame_flags != 0xFF) && error_resilient_mode && seq.enable_order_hint {
            for oh in &mut ref_order_hint {
                *oh = reader.read_bits(seq.order_hint_bits)?;
            }
        }

        if frame_is_intra {
            let (fw, fh, uw) = parse_frame_size(&mut reader, seq, frame_size_override_flag)?;
            let (rw, rh) = parse_render_size(&mut reader, uw, fh)?;
            frame_width = fw;
            frame_height = fh;
            upscaled_width = uw;
            render_width = rw;
            render_height = rh;
            allow_intrabc = if allow_screen_content_tools != 0 && upscaled_width == frame_width {
                reader.read_bool()?
            } else {
                false
            };
        } else {
            let frame_refs_short_signaling = if seq.enable_order_hint {
                reader.read_bool()?
            } else {
                false
            };

            if frame_refs_short_signaling {
                let last_frame_idx = reader.read_bits(3)? as usize;
                let gold_frame_idx = reader.read_bits(3)? as usize;
                ref_frame_idx =
                    set_frame_refs(seq, &ref_order_hint, order_hint, last_frame_idx, gold_frame_idx);
            }

            for slot in &mut ref_frame_idx {
                if !frame_refs_short_signaling {
                    *slot = reader.read_bits(3)? as usize;
                }

                if seq.frame_id_numbers_present_flag {
                    let _delta_frame_id_minus_1 = reader.read_bits(seq.delta_frame_id_length_minus_2 + 2)?;
                }
            }

            if frame_size_override_flag && !error_resilient_mode {
                let (fw, fh, uw, rw, rh) =
                    parse_frame_size_with_refs(&mut reader, seq, refs, &ref_frame_idx)?;
                frame_width = fw;
                frame_height = fh;
                upscaled_width = uw;
                render_width = rw;
                render_height = rh;
            } else {
                let (fw, fh, uw) = parse_frame_size(&mut reader, seq, frame_size_override_flag)?;
                let (rw, rh) = parse_render_size(&mut reader, uw, fh)?;
                frame_width = fw;
                frame_height = fh;
                upscaled_width = uw;
                render_width = rw;
                render_height = rh;
            }

            allow_high_precision_mv = if force_integer_mv != 0 {
                false
            } else {
                reader.read_bool()?
            };
            // read_interpolation_filter()
            if !reader.read_bool()? {
                let _interp_filter = reader.read_bits(2)?;
            }
            let _is_motion_mode_switchable = reader.read_bool()?;
            if !error_resilient_mode && seq.enable_ref_frame_mvs {
                let _use_ref_frame_mvs = reader.read_bool()?;
            }
            allow_intrabc = false;
        }
    }

    if !seq.reduced_still_picture_header && !disable_cdf_update {
        let _disable_frame_end_update_cdf = reader.read_bool()?;
    }

    parse_tile_info(&mut reader, seq, frame_width, frame_height)?;

    let (base_q_idx, delta_q_y_dc, delta_q_u_dc, delta_q_u_ac, delta_q_v_dc, delta_q_v_ac) =
        parse_quantization_params(&mut reader, seq)?;

    let (segmentation_enabled, segmentation) =
        parse_segmentation_params(&mut reader, primary_ref_frame, refs, &ref_frame_idx)?;

    let delta_q_present = read_delta_q_present(&mut reader, base_q_idx)?;

    if delta_q_present && !allow_intrabc && reader.read_bool()? {
        let _delta_lf_res = reader.read_bits(2)?;
        let _delta_lf_multi = reader.read_bool()?;
    }

    let mut coded_lossless = true;
    for seg_id in 0..8 {
        let qindex = get_qindex(base_q_idx, segmentation_enabled, &segmentation, seg_id);
        let lossless = qindex == 0
            && delta_q_y_dc == 0
            && delta_q_u_ac == 0
            && delta_q_u_dc == 0
            && delta_q_v_ac == 0
            && delta_q_v_dc == 0;
        if !lossless {
            coded_lossless = false;
            break;
        }
    }
    let all_lossless = coded_lossless && (frame_width == upscaled_width);

    if !coded_lossless && !allow_intrabc {
        parse_loop_filter_params(&mut reader, seq)?;
    }

    if !coded_lossless && !allow_intrabc && seq.enable_cdef {
        parse_cdef_params(&mut reader, seq)?;
    }

    if !all_lossless && !allow_intrabc && seq.enable_restoration {
        parse_lr_params(&mut reader, seq)?;
    }

    if !coded_lossless {
        let _tx_mode_select = reader.read_bool()?;
    }

    let frame_is_intra = frame_type.is_intra();
    let reference_select = if frame_is_intra {
        false
    } else {
        reader.read_bool()?
    };

    if !frame_is_intra && reference_select && seq.enable_order_hint {
        parse_skip_mode_params(&mut reader, seq, order_hint, &ref_order_hint, &ref_frame_idx)?;
    }

    if !frame_is_intra && !error_resilient_mode && seq.enable_warped_motion {
        let _allow_warped_motion = reader.read_bool()?;
    }

    let _reduced_tx_set = reader.read_bool()?;

    let gm_params = read_global_motion(
        &mut reader,
        frame_is_intra,
        primary_ref_frame,
        refs,
        &ref_frame_idx,
        allow_high_precision_mv,
    )?;

    let fg_start_bit = reader.bit_pos();
    let has_film_grain_slot = show_frame || showable_frame;
    if seq.film_grain_params_present && has_film_grain_slot {
        let _ = parse_film_grain_params(&mut reader, seq, frame_type == FrameType::Inter)?;
    }
    let fg_end_bit = reader.bit_pos();

    let next_slot_state = RefSlot {
        valid: true,
        frame_type,
        order_hint,
        frame_id: current_frame_id,
        width: frame_width,
        height: frame_height,
        upscaled_width,
        render_width,
        render_height,
        segmentation,
        gm_params,
        owner: Some(location),
    };

    Ok(ParsedFrameHeader {
        frame_type,
        show_existing_frame: false,
        frame_to_show_map_idx: None,
        show_frame,
        refresh_frame_flags,
        upscaled_width,
        frame_height,
        has_film_grain_slot,
        fg_start_bit,
        fg_end_bit,
        next_slot_state: Some(next_slot_state),
    })
}

/// Rewrites an `OBU_FRAME`, `OBU_FRAME_HEADER`, or `OBU_REDUNDANT_FRAME_HEADER` payload with new FGS.
///
/// Frames without a `film_grain_params()` syntax slot (`show_existing_frame == 1` or
/// `!show_frame && !showable_frame`) are returned verbatim.
pub(crate) fn rewrite_frame_obu_payload(
    obu_type: ObuType,
    orig_payload: &[u8],
    parsed: &ParsedFrameHeader,
    seq: &SequenceHeader,
    params: Option<&FilmGrainParams>,
) -> Vec<u8> {
    if !parsed.has_film_grain_slot {
        return orig_payload.to_vec();
    }

    let mut writer = BitWriter::with_capacity_bytes(orig_payload.len() + 96);
    writer.copy_bit_range(orig_payload, 0, parsed.fg_start_bit);
    write_film_grain_params(&mut writer, params, seq, parsed.frame_type == FrameType::Inter);

    match obu_type {
        ObuType::Frame => {
            // AV1 §5.3.5: OBU_FRAME separates header and tile_group with byte_alignment().
            writer.write_byte_alignment();
            let mut out = writer.into_bytes();
            let orig_tile_start = parsed.fg_end_bit.div_ceil(8);
            if orig_tile_start <= orig_payload.len() {
                out.extend_from_slice(&orig_payload[orig_tile_start..]);
            }

            out
        },
        _ => {
            // AV1 §5.3.4: standalone frame headers end with trailing_bits().
            writer.write_trailing_bits();
            writer.into_bytes()
        },
    }
}

fn read_screen_content_mv_flags(
    reader: &mut BitReader<'_>,
    seq: &SequenceHeader,
    frame_is_intra: bool,
) -> Result<(u8, u8), Av1FgsError> {
    let allow_screen_content_tools = if seq.seq_force_screen_content_tools == 2 {
        reader.read_bit()?
    } else {
        seq.seq_force_screen_content_tools
    };

    let mut force_integer_mv = if allow_screen_content_tools == 0 {
        0
    } else if seq.seq_force_integer_mv == 2 {
        reader.read_bit()?
    } else {
        seq.seq_force_integer_mv
    };

    if frame_is_intra {
        force_integer_mv = 1;
    }

    Ok((allow_screen_content_tools, force_integer_mv))
}

fn read_delta_q_present(reader: &mut BitReader<'_>, base_q_idx: i32) -> Result<bool, Av1FgsError> {
    if base_q_idx <= 0 {
        return Ok(false);
    }

    let present = reader.read_bool()?;
    if present {
        let _delta_q_res = reader.read_bits(2)?;
    }

    Ok(present)
}

fn read_global_motion(
    reader: &mut BitReader<'_>,
    frame_is_intra: bool,
    primary_ref_frame: usize,
    refs: &RefSlots,
    ref_frame_idx: &[usize; REFS_PER_FRAME],
    allow_high_precision_mv: bool,
) -> Result<[[i32; 6]; REFS_PER_FRAME], Av1FgsError> {
    if frame_is_intra {
        return Ok(identity_gm_params());
    }

    let prev_gm = if primary_ref_frame == PRIMARY_REF_NONE {
        identity_gm_params()
    } else {
        refs.slot(ref_frame_idx[primary_ref_frame]).gm_params
    };

    parse_global_motion_params(reader, allow_high_precision_mv, &prev_gm)
}

fn parse_frame_size(
    reader: &mut BitReader<'_>,
    seq: &SequenceHeader,
    frame_size_override_flag: bool,
) -> Result<(u32, u32, u32), Av1FgsError> {
    let (mut frame_width, frame_height) = if frame_size_override_flag {
        let width = reader.read_bits(seq.frame_width_bits_minus_1 + 1)? + 1;
        let height = reader.read_bits(seq.frame_height_bits_minus_1 + 1)? + 1;
        (width, height)
    } else {
        (seq.max_frame_width_minus_1 + 1, seq.max_frame_height_minus_1 + 1)
    };

    let upscaled_width = parse_superres_params(reader, seq, &mut frame_width)?;
    Ok((frame_width, frame_height, upscaled_width))
}

fn parse_superres_params(
    reader: &mut BitReader<'_>,
    seq: &SequenceHeader,
    frame_width: &mut u32,
) -> Result<u32, Av1FgsError> {
    let upscaled_width = *frame_width;
    let use_superres = if seq.enable_superres {
        reader.read_bool()?
    } else {
        false
    };

    if use_superres {
        let coded_denom = reader.read_bits(SUPERRES_DENOM_BITS)?;
        let denom = coded_denom + SUPERRES_DENOM_MIN;
        *frame_width = (upscaled_width * SUPERRES_NUM + (denom / 2)) / denom;
    }

    Ok(upscaled_width)
}

fn parse_render_size(
    reader: &mut BitReader<'_>,
    upscaled_width: u32,
    frame_height: u32,
) -> Result<(u32, u32), Av1FgsError> {
    if reader.read_bool()? {
        let rw = reader.read_bits(16)? + 1;
        let rh = reader.read_bits(16)? + 1;
        Ok((rw, rh))
    } else {
        Ok((upscaled_width, frame_height))
    }
}

fn parse_frame_size_with_refs(
    reader: &mut BitReader<'_>,
    seq: &SequenceHeader,
    refs: &RefSlots,
    ref_frame_idx: &[usize; REFS_PER_FRAME],
) -> Result<(u32, u32, u32, u32, u32), Av1FgsError> {
    for &slot_idx in ref_frame_idx {
        if reader.read_bool()? {
            let slot = refs.slot(slot_idx);
            let mut fw = slot.upscaled_width;
            let fh = slot.height;
            let rw = slot.render_width;
            let rh = slot.render_height;
            let uw = parse_superres_params(reader, seq, &mut fw)?;
            return Ok((fw, fh, uw, rw, rh));
        }
    }
    let (fw, fh, uw) = parse_frame_size(reader, seq, true)?;
    let (rw, rh) = parse_render_size(reader, uw, fh)?;
    Ok((fw, fh, uw, rw, rh))
}
