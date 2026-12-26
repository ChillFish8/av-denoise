use crate::bitstream::BitReader;
use crate::error::Av1FgsError;
use crate::frame_refs::{
    NUM_REF_FRAMES,
    PRIMARY_REF_NONE,
    REFS_PER_FRAME,
    RefSlots,
    SavedSegmentation,
    WARPEDMODEL_PREC_BITS,
    get_relative_dist,
    identity_gm_params,
};
use crate::seq_header::SequenceHeader;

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

pub(super) fn parse_tile_info(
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

fn read_chroma_delta_q(
    reader: &mut BitReader<'_>,
    seq: &SequenceHeader,
) -> Result<(i32, i32, i32, i32), Av1FgsError> {
    if seq.num_planes <= 1 {
        return Ok((0, 0, 0, 0));
    }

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
        return Ok((u_dc, u_ac, v_dc, v_ac));
    }
    Ok((u_dc, u_ac, u_dc, u_ac))
}

pub(super) fn parse_quantization_params(
    reader: &mut BitReader<'_>,
    seq: &SequenceHeader,
) -> Result<(i32, i32, i32, i32, i32, i32), Av1FgsError> {
    let base_q_idx = reader.read_bits(8)? as i32;
    let delta_q_y_dc = read_delta_q(reader)?;
    let (delta_q_u_dc, delta_q_u_ac, delta_q_v_dc, delta_q_v_ac) = read_chroma_delta_q(reader, seq)?;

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

fn read_segmentation_update_flag(
    reader: &mut BitReader<'_>,
    primary_ref_frame: usize,
) -> Result<bool, Av1FgsError> {
    if primary_ref_frame == PRIMARY_REF_NONE {
        return Ok(true);
    }

    let update_map = reader.read_bool()?;
    if update_map {
        let _temporal_update = reader.read_bool()?;
    }
    reader.read_bool()
}

fn read_segmentation_feature_value(reader: &mut BitReader<'_>, feat: usize) -> Result<i16, Av1FgsError> {
    let bits = SEGMENTATION_FEATURE_BITS[feat];
    if bits == 0 {
        return Ok(0);
    }

    let limit = SEGMENTATION_FEATURE_MAX[feat];
    let value = if SEGMENTATION_FEATURE_SIGNED[feat] {
        reader.read_su(bits + 1)?.clamp(-limit, limit)
    } else {
        (reader.read_bits(bits)? as i32).clamp(0, limit)
    };
    Ok(value as i16)
}

pub(super) fn parse_segmentation_params(
    reader: &mut BitReader<'_>,
    primary_ref_frame: usize,
    refs: &RefSlots,
    ref_frame_idx: &[usize; REFS_PER_FRAME],
) -> Result<(bool, SavedSegmentation), Av1FgsError> {
    let segmentation_enabled = reader.read_bool()?;
    if !segmentation_enabled {
        return Ok((false, SavedSegmentation::default()));
    }

    let segmentation_update_data = read_segmentation_update_flag(reader, primary_ref_frame)?;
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
                seg.feature_data[seg_id][feat] = read_segmentation_feature_value(reader, feat)?;
            }
        }
    }

    Ok((true, seg))
}

pub(super) fn get_qindex(
    base_q_idx: i32,
    segmentation_enabled: bool,
    seg: &SavedSegmentation,
    seg_id: usize,
) -> i32 {
    if segmentation_enabled && seg.feature_enabled[seg_id][0] {
        (base_q_idx + i32::from(seg.feature_data[seg_id][0])).clamp(0, 255)
    } else {
        base_q_idx
    }
}

pub(super) fn parse_loop_filter_params(
    reader: &mut BitReader<'_>,
    seq: &SequenceHeader,
) -> Result<(), Av1FgsError> {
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

pub(super) fn parse_cdef_params(reader: &mut BitReader<'_>, seq: &SequenceHeader) -> Result<(), Av1FgsError> {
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

pub(super) fn parse_lr_params(reader: &mut BitReader<'_>, seq: &SequenceHeader) -> Result<(), Av1FgsError> {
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

fn is_skip_mode_allowed(
    forward_idx: Option<usize>,
    backward_idx: Option<usize>,
    forward_hint: u32,
    order_hint_bits: u8,
    ref_order_hint: &[u32; NUM_REF_FRAMES],
    ref_frame_idx: &[usize; REFS_PER_FRAME],
) -> bool {
    if forward_idx.is_none() {
        return false;
    }
    if backward_idx.is_some() {
        return true;
    }

    let mut second_forward: Option<(usize, u32)> = None;
    for (i, &slot) in ref_frame_idx.iter().enumerate() {
        let ref_hint = ref_order_hint[slot];
        if get_relative_dist(ref_hint, forward_hint, order_hint_bits) < 0
            && second_forward.is_none_or(|(_, sfh)| get_relative_dist(ref_hint, sfh, order_hint_bits) > 0)
        {
            second_forward = Some((i, ref_hint));
        }
    }
    second_forward.is_some()
}

pub(super) fn parse_skip_mode_params(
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

    if is_skip_mode_allowed(
        forward_idx,
        backward_idx,
        forward_hint,
        seq.order_hint_bits,
        ref_order_hint,
        ref_frame_idx,
    ) {
        let _skip_mode_present = reader.read_bool()?;
    }
    Ok(())
}

fn read_gm_type(reader: &mut BitReader<'_>) -> Result<u8, Av1FgsError> {
    if !reader.read_bool()? {
        return Ok(GM_IDENTITY);
    }
    if reader.read_bool()? {
        return Ok(GM_ROTZOOM);
    }
    if reader.read_bool()? {
        return Ok(GM_TRANSLATION);
    }
    Ok(GM_AFFINE)
}

pub(super) fn parse_global_motion_params(
    reader: &mut BitReader<'_>,
    allow_high_precision_mv: bool,
    prev_gm_params: &[[i32; 6]; REFS_PER_FRAME],
) -> Result<[[i32; 6]; REFS_PER_FRAME], Av1FgsError> {
    let mut gm_params = identity_gm_params();

    for ref_idx in 0..REFS_PER_FRAME {
        let gm_type = read_gm_type(reader)?;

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

fn global_param_precision(gm_type: u8, idx: usize, allow_high_precision_mv: bool) -> (u32, i32) {
    if idx >= 2 {
        return (GM_ABS_ALPHA_BITS, GM_ALPHA_PREC_BITS);
    }
    if gm_type == GM_TRANSLATION {
        let shift = i32::from(!allow_high_precision_mv);
        return (
            GM_ABS_TRANS_ONLY_BITS - (shift as u32),
            GM_TRANS_ONLY_PREC_BITS - shift,
        );
    }
    (GM_ABS_TRANS_BITS, GM_TRANS_PREC_BITS)
}

fn read_global_param(
    reader: &mut BitReader<'_>,
    gm_type: u8,
    idx: usize,
    allow_high_precision_mv: bool,
    prev_val: i32,
) -> Result<i32, Av1FgsError> {
    let (abs_bits, prec_bits) = global_param_precision(gm_type, idx, allow_high_precision_mv);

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
