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
    SavedSegmentation,
    WARPEDMODEL_PREC_BITS,
    get_relative_dist,
    identity_gm_params,
    set_frame_refs,
};
use crate::grain_params::{FilmGrainParams, parse_film_grain_params, write_film_grain_params};
use crate::obu::ObuType;
use crate::seq_header::SequenceHeader;

const SUPERRES_DENOM_BITS: u8 = 3;
const SUPERRES_DENOM_MIN: u32 = 9;
const SUPERRES_NUM: u32 = 8;

const MAX_TILE_WIDTH: u32 = 4096;
const MAX_TILE_AREA: u32 = 4096 * 2304;
const MAX_TILE_COLS: u32 = 64;
const MAX_TILE_ROWS: u32 = 64;

const SEGMENTATION_FEATURE_BITS: [u8; 8] = [8, 6, 6, 6, 6, 3, 0, 0];
const SEGMENTATION_FEATURE_SIGNED: [bool; 8] = [true, true, true, true, true, false, false, false];
const SEGMENTATION_FEATURE_MAX: [i32; 8] = [255, 63, 63, 63, 63, 7, 0, 0];

const GM_IDENTITY: u8 = 0;
const GM_TRANSLATION: u8 = 1;
const GM_ROTZOOM: u8 = 2;
const GM_AFFINE: u8 = 3;

const GM_ABS_ALPHA_BITS: u32 = 12;
const GM_ALPHA_PREC_BITS: i32 = 15;
const GM_ABS_TRANS_BITS: u32 = 12;
const GM_TRANS_PREC_BITS: i32 = 6;
const GM_ABS_TRANS_ONLY_BITS: u32 = 9;
const GM_TRANS_ONLY_PREC_BITS: i32 = 3;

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
        let allow_screen_content_tools = if seq.seq_force_screen_content_tools == 2 {
            reader.read_bit()?
        } else {
            seq.seq_force_screen_content_tools
        };
        let mut force_integer_mv = if allow_screen_content_tools != 0 {
            if seq.seq_force_integer_mv == 2 {
                reader.read_bit()?
            } else {
                seq.seq_force_integer_mv
            }
        } else {
            0
        };
        if frame_is_intra {
            force_integer_mv = 1;
        }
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

    let delta_q_present = if base_q_idx > 0 {
        let present = reader.read_bool()?;
        if present {
            let _delta_q_res = reader.read_bits(2)?;
        }
        present
    } else {
        false
    };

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

    let gm_params = if frame_is_intra {
        identity_gm_params()
    } else {
        let prev_gm = if primary_ref_frame == PRIMARY_REF_NONE {
            identity_gm_params()
        } else {
            refs.slot(ref_frame_idx[primary_ref_frame]).gm_params
        };
        parse_global_motion_params(&mut reader, allow_high_precision_mv, &prev_gm)?
    };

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

fn tile_log2(blk_size: u32, target: u32) -> u32 {
    let mut shift = 0u32;
    while (blk_size << shift) < target {
        shift += 1;
    }
    shift
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the AV1 §5.9.15 tile_info spacing bounds"
)]
fn parse_tile_spacing(
    reader: &mut BitReader<'_>,
    sb_cols: u32,
    sb_rows: u32,
    max_tile_width_sb: u32,
    min_log2_tile_cols: u32,
    max_log2_tile_cols: u32,
    max_log2_tile_rows: u32,
    min_log2_tiles: u32,
    uniform_tile_spacing_flag: bool,
) -> Result<(u32, u32), Av1FgsError> {
    if uniform_tile_spacing_flag {
        let mut cols_log2 = min_log2_tile_cols;
        while cols_log2 < max_log2_tile_cols && reader.read_bool()? {
            cols_log2 += 1;
        }
        let min_log2_tile_rows = min_log2_tiles.saturating_sub(cols_log2);
        let mut rows_log2 = min_log2_tile_rows;
        while rows_log2 < max_log2_tile_rows && reader.read_bool()? {
            rows_log2 += 1;
        }
        return Ok((cols_log2, rows_log2));
    }

    let mut widest_tile_sb = 0u32;
    let mut start_sb = 0u32;
    let mut tile_cols = 0u32;
    while start_sb < sb_cols {
        let max_width = (sb_cols - start_sb).min(max_tile_width_sb);
        let size_sb = reader.read_ns(max_width)? + 1;
        widest_tile_sb = widest_tile_sb.max(size_sb);
        start_sb += size_sb;
        tile_cols += 1;
    }

    let cols_log2 = tile_log2(1, tile_cols);
    let max_tile_area_sb = if min_log2_tiles > 0 {
        (sb_rows * sb_cols) >> (min_log2_tiles + 1)
    } else {
        sb_rows * sb_cols
    };
    let max_tile_height_sb = (max_tile_area_sb / widest_tile_sb.max(1)).max(1);
    let mut start_sb = 0u32;
    let mut tile_rows = 0u32;
    while start_sb < sb_rows {
        let max_height = (sb_rows - start_sb).min(max_tile_height_sb);
        let size_sb = reader.read_ns(max_height)? + 1;
        start_sb += size_sb;
        tile_rows += 1;
    }

    let rows_log2 = tile_log2(1, tile_rows);
    Ok((cols_log2, rows_log2))
}

fn parse_tile_info(
    reader: &mut BitReader<'_>,
    seq: &SequenceHeader,
    frame_width: u32,
    frame_height: u32,
) -> Result<(), Av1FgsError> {
    let mi_cols = 2 * ((frame_width + 7) >> 3);
    let mi_rows = 2 * ((frame_height + 7) >> 3);
    let sb_cols = if seq.use_128x128_superblock {
        (mi_cols + 31) >> 5
    } else {
        (mi_cols + 15) >> 4
    };
    let sb_rows = if seq.use_128x128_superblock {
        (mi_rows + 31) >> 5
    } else {
        (mi_rows + 15) >> 4
    };
    let sb_shift = if seq.use_128x128_superblock { 5 } else { 4 };
    let sb_size = sb_shift + 2;
    let max_tile_width_sb = MAX_TILE_WIDTH >> sb_size;
    let max_tile_area_sb = MAX_TILE_AREA >> (2 * sb_size);
    let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_tile_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
    let max_log2_tile_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
    let min_log2_tiles = min_log2_tile_cols.max(tile_log2(max_tile_area_sb, sb_rows * sb_cols));

    let uniform_tile_spacing_flag = reader.read_bool()?;
    let (tile_cols_log2, tile_rows_log2) = parse_tile_spacing(
        reader,
        sb_cols,
        sb_rows,
        max_tile_width_sb,
        min_log2_tile_cols,
        max_log2_tile_cols,
        max_log2_tile_rows,
        min_log2_tiles,
        uniform_tile_spacing_flag,
    )?;

    if tile_cols_log2 > 0 || tile_rows_log2 > 0 {
        let _context_update_tile_id = reader.read_bits((tile_rows_log2 + tile_cols_log2) as u8)?;
        let _tile_size_bytes_minus_1 = reader.read_bits(2)?;
    }

    Ok(())
}

fn read_delta_q(reader: &mut BitReader<'_>) -> Result<i32, Av1FgsError> {
    if reader.read_bool()? {
        reader.read_su(7)
    } else {
        Ok(0)
    }
}

fn parse_quantization_params(
    reader: &mut BitReader<'_>,
    seq: &SequenceHeader,
) -> Result<(i32, i32, i32, i32, i32, i32), Av1FgsError> {
    let base_q_idx = reader.read_bits(8)? as i32;
    let delta_q_y_dc = read_delta_q(reader)?;
    let (delta_q_u_dc, delta_q_u_ac, delta_q_v_dc, delta_q_v_ac) = if seq.num_planes > 1 {
        let diff_uv_delta = if seq.separate_uv_delta_q {
            reader.read_bool()?
        } else {
            false
        };
        let u_dc = read_delta_q(reader)?;
        let u_ac = read_delta_q(reader)?;
        if diff_uv_delta {
            let v_dc = read_delta_q(reader)?;
            let v_ac = read_delta_q(reader)?;
            (u_dc, u_ac, v_dc, v_ac)
        } else {
            (u_dc, u_ac, u_dc, u_ac)
        }
    } else {
        (0, 0, 0, 0)
    };

    if reader.read_bool()? {
        let _qm_y = reader.read_bits(4)?;
        let _qm_u = reader.read_bits(4)?;
        if seq.separate_uv_delta_q {
            let _qm_v = reader.read_bits(4)?;
        }
    }

    Ok((
        base_q_idx,
        delta_q_y_dc,
        delta_q_u_dc,
        delta_q_u_ac,
        delta_q_v_dc,
        delta_q_v_ac,
    ))
}

fn parse_segmentation_params(
    reader: &mut BitReader<'_>,
    primary_ref_frame: usize,
    refs: &RefSlots,
    ref_frame_idx: &[usize; REFS_PER_FRAME],
) -> Result<(bool, SavedSegmentation), Av1FgsError> {
    let segmentation_enabled = reader.read_bool()?;
    if !segmentation_enabled {
        return Ok((false, SavedSegmentation::default()));
    }

    let segmentation_update_data = if primary_ref_frame == PRIMARY_REF_NONE {
        true
    } else {
        let update_map = reader.read_bool()?;
        if update_map {
            let _temporal_update = reader.read_bool()?;
        }
        reader.read_bool()?
    };

    if !segmentation_update_data {
        let inherited = refs.slot(ref_frame_idx[primary_ref_frame]).segmentation;
        return Ok((true, inherited));
    }

    let mut seg = SavedSegmentation::default();
    for seg_id in 0..8 {
        for feat in 0..8 {
            let enabled = reader.read_bool()?;
            seg.feature_enabled[seg_id][feat] = enabled;
            if enabled {
                let bits = SEGMENTATION_FEATURE_BITS[feat];
                let limit = SEGMENTATION_FEATURE_MAX[feat];
                let val = if bits > 0 {
                    if SEGMENTATION_FEATURE_SIGNED[feat] {
                        reader.read_su(bits + 1)?.clamp(-limit, limit)
                    } else {
                        (reader.read_bits(bits)? as i32).clamp(0, limit)
                    }
                } else {
                    0
                };
                seg.feature_data[seg_id][feat] = val as i16;
            }
        }
    }

    Ok((true, seg))
}

fn get_qindex(base_q_idx: i32, segmentation_enabled: bool, seg: &SavedSegmentation, seg_id: usize) -> i32 {
    if segmentation_enabled && seg.feature_enabled[seg_id][0] {
        (base_q_idx + i32::from(seg.feature_data[seg_id][0])).clamp(0, 255)
    } else {
        base_q_idx
    }
}

fn parse_loop_filter_params(reader: &mut BitReader<'_>, seq: &SequenceHeader) -> Result<(), Av1FgsError> {
    let lf0 = reader.read_bits(6)?;
    let lf1 = reader.read_bits(6)?;
    if seq.num_planes > 1 && (lf0 != 0 || lf1 != 0) {
        let _lf2 = reader.read_bits(6)?;
        let _lf3 = reader.read_bits(6)?;
    }
    let _sharpness = reader.read_bits(3)?;
    if reader.read_bool()? && reader.read_bool()? {
        for _ in 0..8 {
            if reader.read_bool()? {
                let _delta = reader.read_su(7)?;
            }
        }
        for _ in 0..2 {
            if reader.read_bool()? {
                let _delta = reader.read_su(7)?;
            }
        }
    }
    Ok(())
}

fn parse_cdef_params(reader: &mut BitReader<'_>, seq: &SequenceHeader) -> Result<(), Av1FgsError> {
    let _damping_minus_3 = reader.read_bits(2)?;
    let cdef_bits = reader.read_bits(2)?;
    for _ in 0..(1u32 << cdef_bits) {
        let _y_pri = reader.read_bits(4)?;
        let _y_sec = reader.read_bits(2)?;
        if seq.num_planes > 1 {
            let _uv_pri = reader.read_bits(4)?;
            let _uv_sec = reader.read_bits(2)?;
        }
    }
    Ok(())
}

fn parse_lr_params(reader: &mut BitReader<'_>, seq: &SequenceHeader) -> Result<(), Av1FgsError> {
    let mut uses_lr = false;
    let mut uses_chroma_lr = false;
    for i in 0..seq.num_planes {
        let lr_type = reader.read_bits(2)?;
        if lr_type != 0 {
            uses_lr = true;
            if i > 0 {
                uses_chroma_lr = true;
            }
        }
    }
    if uses_lr {
        if seq.use_128x128_superblock {
            let _lr_unit_shift = reader.read_bits(1)?;
        } else {
            let first = reader.read_bits(1)?;
            if first != 0 {
                let _extra = reader.read_bits(1)?;
            }
        }
        if seq.subsampling_x && seq.subsampling_y && uses_chroma_lr {
            let _lr_uv_shift = reader.read_bits(1)?;
        }
    }
    Ok(())
}

fn parse_skip_mode_params(
    reader: &mut BitReader<'_>,
    seq: &SequenceHeader,
    order_hint: u32,
    ref_order_hint: &[u32; NUM_REF_FRAMES],
    ref_frame_idx: &[usize; REFS_PER_FRAME],
) -> Result<(), Av1FgsError> {
    let mut forward_idx: Option<usize> = None;
    let mut forward_hint = 0u32;
    let mut backward_idx: Option<usize> = None;
    let mut backward_hint = 0u32;

    for (i, &slot) in ref_frame_idx.iter().enumerate() {
        let ref_hint = ref_order_hint[slot];
        let dist = get_relative_dist(ref_hint, order_hint, seq.order_hint_bits);
        if dist < 0 {
            if forward_idx.is_none() || get_relative_dist(ref_hint, forward_hint, seq.order_hint_bits) > 0 {
                forward_idx = Some(i);
                forward_hint = ref_hint;
            }
        } else if dist > 0
            && (backward_idx.is_none() || get_relative_dist(ref_hint, backward_hint, seq.order_hint_bits) < 0)
        {
            backward_idx = Some(i);
            backward_hint = ref_hint;
        }
    }

    let skip_mode_allowed = if forward_idx.is_none() {
        false
    } else if backward_idx.is_some() {
        true
    } else {
        let mut second_forward: Option<(usize, u32)> = None;
        for (i, &slot) in ref_frame_idx.iter().enumerate() {
            let ref_hint = ref_order_hint[slot];
            if get_relative_dist(ref_hint, forward_hint, seq.order_hint_bits) < 0
                && second_forward
                    .is_none_or(|(_, sfh)| get_relative_dist(ref_hint, sfh, seq.order_hint_bits) > 0)
            {
                second_forward = Some((i, ref_hint));
            }
        }
        second_forward.is_some()
    };

    if skip_mode_allowed {
        let _skip_mode_present = reader.read_bool()?;
    }
    Ok(())
}

fn parse_global_motion_params(
    reader: &mut BitReader<'_>,
    allow_high_precision_mv: bool,
    prev_gm_params: &[[i32; 6]; REFS_PER_FRAME],
) -> Result<[[i32; 6]; REFS_PER_FRAME], Av1FgsError> {
    let mut gm_params = identity_gm_params();

    for ref_idx in 0..REFS_PER_FRAME {
        let is_global = reader.read_bool()?;
        let gm_type = if is_global {
            if reader.read_bool()? {
                GM_ROTZOOM
            } else if reader.read_bool()? {
                GM_TRANSLATION
            } else {
                GM_AFFINE
            }
        } else {
            GM_IDENTITY
        };

        if gm_type >= GM_ROTZOOM {
            gm_params[ref_idx][2] = read_global_param(
                reader,
                gm_type,
                2,
                allow_high_precision_mv,
                prev_gm_params[ref_idx][2],
            )?;
            gm_params[ref_idx][3] = read_global_param(
                reader,
                gm_type,
                3,
                allow_high_precision_mv,
                prev_gm_params[ref_idx][3],
            )?;
            if gm_type == GM_AFFINE {
                gm_params[ref_idx][4] = read_global_param(
                    reader,
                    gm_type,
                    4,
                    allow_high_precision_mv,
                    prev_gm_params[ref_idx][4],
                )?;
                gm_params[ref_idx][5] = read_global_param(
                    reader,
                    gm_type,
                    5,
                    allow_high_precision_mv,
                    prev_gm_params[ref_idx][5],
                )?;
            } else {
                gm_params[ref_idx][4] = -gm_params[ref_idx][3];
                gm_params[ref_idx][5] = gm_params[ref_idx][2];
            }
        }
        if gm_type >= GM_TRANSLATION {
            gm_params[ref_idx][0] = read_global_param(
                reader,
                gm_type,
                0,
                allow_high_precision_mv,
                prev_gm_params[ref_idx][0],
            )?;
            gm_params[ref_idx][1] = read_global_param(
                reader,
                gm_type,
                1,
                allow_high_precision_mv,
                prev_gm_params[ref_idx][1],
            )?;
        }
    }

    Ok(gm_params)
}

fn read_global_param(
    reader: &mut BitReader<'_>,
    gm_type: u8,
    idx: usize,
    allow_high_precision_mv: bool,
    prev_val: i32,
) -> Result<i32, Av1FgsError> {
    let (abs_bits, prec_bits) = if idx < 2 {
        if gm_type == GM_TRANSLATION {
            let shift = i32::from(!allow_high_precision_mv);
            (
                GM_ABS_TRANS_ONLY_BITS - (shift as u32),
                GM_TRANS_ONLY_PREC_BITS - shift,
            )
        } else {
            (GM_ABS_TRANS_BITS, GM_TRANS_PREC_BITS)
        }
    } else {
        (GM_ABS_ALPHA_BITS, GM_ALPHA_PREC_BITS)
    };

    let prec_diff = WARPEDMODEL_PREC_BITS - prec_bits;
    let round = if (idx % 3) == 2 {
        1 << WARPEDMODEL_PREC_BITS
    } else {
        0
    };
    let sub = if (idx % 3) == 2 { 1 << prec_bits } else { 0 };
    let mx = 1i32 << abs_bits;
    let ref_val = (prev_val >> prec_diff) - sub;
    let decoded = reader.read_signed_subexp_with_ref(-mx, mx + 1, ref_val)?;
    Ok((decoded << prec_diff) + round)
}
