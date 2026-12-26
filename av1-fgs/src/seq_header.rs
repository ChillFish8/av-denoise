use crate::bitstream::BitReader;
use crate::error::Av1FgsError;

const SELECT_SCREEN_CONTENT_TOOLS: u8 = 2;
const SELECT_INTEGER_MV: u8 = 2;

const CP_BT_709: u32 = 1;
const CP_UNSPECIFIED: u32 = 2;
const TC_UNSPECIFIED: u32 = 2;
const TC_SRGB: u32 = 13;
const MC_IDENTITY: u32 = 0;
const MC_UNSPECIFIED: u32 = 2;

/// Chroma subsampling format signaled by an AV1 sequence header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Subsampling {
    /// Monochrome 4:0:0 (luma only).
    Yuv400,
    /// Planar 4:2:0.
    Yuv420,
    /// Planar 4:2:2.
    Yuv422,
    /// Planar 4:4:4.
    Yuv444,
}

/// Public summary of an AV1 stream's sequence header parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceInfo {
    /// AV1 profile (`0` = Main, `1` = High, `2` = Professional).
    pub seq_profile: u8,
    /// Coded bit depth (`8`, `10`, or `12`).
    pub bit_depth: u8,
    /// Chroma subsampling format.
    pub subsampling: Subsampling,
    /// `true` for 4:0:0 monochrome streams.
    pub mono_chrome: bool,
    /// `true` for full-range (`0..=255`), `false` for limited/studio range.
    pub color_range: bool,
    /// Maximum coded frame width (`max_frame_width_minus_1 + 1`).
    pub max_width: u32,
    /// Maximum coded frame height (`max_frame_height_minus_1 + 1`).
    pub max_height: u32,
    /// Whether `film_grain_params()` is signaled in frame headers of the input stream.
    pub film_grain_params_present: bool,
}

/// Complete parsed AV1 §5.5.1 `sequence_header_obu()` state needed for frame header parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SequenceHeader {
    pub(crate) seq_profile: u8,
    pub(crate) still_picture: bool,
    pub(crate) reduced_still_picture_header: bool,
    pub(crate) timing_info_present_flag: bool,
    pub(crate) equal_picture_interval: bool,
    pub(crate) decoder_model_info_present_flag: bool,
    pub(crate) buffer_delay_length_minus_1: u8,
    pub(crate) buffer_removal_time_length_minus_1: u8,
    pub(crate) frame_presentation_time_length_minus_1: u8,
    pub(crate) operating_points_cnt_minus_1: u8,
    pub(crate) operating_point_idc: Vec<u16>,
    pub(crate) decoder_model_present_for_this_op: Vec<bool>,
    pub(crate) frame_width_bits_minus_1: u8,
    pub(crate) frame_height_bits_minus_1: u8,
    pub(crate) max_frame_width_minus_1: u32,
    pub(crate) max_frame_height_minus_1: u32,
    pub(crate) frame_id_numbers_present_flag: bool,
    pub(crate) delta_frame_id_length_minus_2: u8,
    pub(crate) additional_frame_id_length_minus_1: u8,
    pub(crate) use_128x128_superblock: bool,
    pub(crate) enable_filter_intra: bool,
    pub(crate) enable_intra_edge_filter: bool,
    pub(crate) enable_interintra_compound: bool,
    pub(crate) enable_masked_compound: bool,
    pub(crate) enable_warped_motion: bool,
    pub(crate) enable_dual_filter: bool,
    pub(crate) enable_order_hint: bool,
    pub(crate) enable_jnt_comp: bool,
    pub(crate) enable_ref_frame_mvs: bool,
    pub(crate) seq_force_screen_content_tools: u8,
    pub(crate) seq_force_integer_mv: u8,
    pub(crate) order_hint_bits: u8,
    pub(crate) enable_superres: bool,
    pub(crate) enable_cdef: bool,
    pub(crate) enable_restoration: bool,
    pub(crate) bit_depth: u8,
    pub(crate) mono_chrome: bool,
    pub(crate) num_planes: u8,
    pub(crate) subsampling_x: bool,
    pub(crate) subsampling_y: bool,
    pub(crate) color_range: bool,
    pub(crate) separate_uv_delta_q: bool,
    pub(crate) film_grain_params_present: bool,
    pub(crate) fg_flag_bit: usize,
}

impl SequenceHeader {
    pub(crate) fn parse(payload: &[u8]) -> Result<Self, Av1FgsError> {
        let mut reader = BitReader::new(payload);

        let seq_profile = reader.read_bits(3)? as u8;
        if seq_profile > 2 {
            return Err(Av1FgsError::InvalidBitstream(format!(
                "unsupported seq_profile {seq_profile}"
            )));
        }
        let still_picture = reader.read_bool()?;
        let reduced_still_picture_header = reader.read_bool()?;

        let mut timing_info_present_flag = false;
        let mut equal_picture_interval = false;
        let mut decoder_model_info_present_flag = false;
        let mut buffer_delay_length_minus_1 = 0u8;
        let mut buffer_removal_time_length_minus_1 = 0u8;
        let mut frame_presentation_time_length_minus_1 = 0u8;
        let operating_points_cnt_minus_1: u8;
        let mut operating_point_idc = Vec::new();
        let mut decoder_model_present_for_this_op = Vec::new();

        if reduced_still_picture_header {
            operating_points_cnt_minus_1 = 0;
            operating_point_idc.push(0);
            let _seq_level_idx_0 = reader.read_bits(5)?;
            decoder_model_present_for_this_op.push(false);
        } else {
            timing_info_present_flag = reader.read_bool()?;
            if timing_info_present_flag {
                let _num_units_in_display_tick = reader.read_bits(32)?;
                let _time_scale = reader.read_bits(32)?;
                equal_picture_interval = reader.read_bool()?;
                if equal_picture_interval {
                    let _num_ticks_per_picture_minus_1 = reader.read_uvlc()?;
                }
                decoder_model_info_present_flag = reader.read_bool()?;
                if decoder_model_info_present_flag {
                    buffer_delay_length_minus_1 = reader.read_bits(5)? as u8;
                    let _num_units_in_decoding_tick = reader.read_bits(32)?;
                    buffer_removal_time_length_minus_1 = reader.read_bits(5)? as u8;
                    frame_presentation_time_length_minus_1 = reader.read_bits(5)? as u8;
                }
            }

            let initial_display_delay_present_flag = reader.read_bool()?;
            operating_points_cnt_minus_1 = reader.read_bits(5)? as u8;
            let op_count = usize::from(operating_points_cnt_minus_1) + 1;
            operating_point_idc.reserve(op_count);
            decoder_model_present_for_this_op.reserve(op_count);

            for _ in 0..op_count {
                let idc = reader.read_bits(12)? as u16;
                operating_point_idc.push(idc);
                let seq_level_idx = reader.read_bits(5)?;
                if seq_level_idx > 7 {
                    let _seq_tier = reader.read_bool()?;
                }
                let dm_present = read_decoder_model_present(
                    &mut reader,
                    decoder_model_info_present_flag,
                    buffer_delay_length_minus_1,
                )?;
                decoder_model_present_for_this_op.push(dm_present);

                if initial_display_delay_present_flag && reader.read_bool()? {
                    let _initial_display_delay_minus_1 = reader.read_bits(4)?;
                }
            }
        }

        let frame_width_bits_minus_1 = reader.read_bits(4)? as u8;
        let frame_height_bits_minus_1 = reader.read_bits(4)? as u8;
        let max_frame_width_minus_1 = reader.read_bits(frame_width_bits_minus_1 + 1)?;
        let max_frame_height_minus_1 = reader.read_bits(frame_height_bits_minus_1 + 1)?;

        let mut frame_id_numbers_present_flag = false;
        let mut delta_frame_id_length_minus_2 = 0u8;
        let mut additional_frame_id_length_minus_1 = 0u8;
        if !reduced_still_picture_header {
            frame_id_numbers_present_flag = reader.read_bool()?;
            if frame_id_numbers_present_flag {
                delta_frame_id_length_minus_2 = reader.read_bits(4)? as u8;
                additional_frame_id_length_minus_1 = reader.read_bits(3)? as u8;
            }
        }

        let use_128x128_superblock = reader.read_bool()?;
        let enable_filter_intra = reader.read_bool()?;
        let enable_intra_edge_filter = reader.read_bool()?;

        let coding_tools = parse_coding_tools(&mut reader, reduced_still_picture_header)?;

        let enable_superres = reader.read_bool()?;
        let enable_cdef = reader.read_bool()?;
        let enable_restoration = reader.read_bool()?;

        let color_config = parse_color_config(&mut reader, seq_profile)?;

        let fg_flag_bit = reader.bit_pos();
        let film_grain_params_present = reader.read_bool()?;

        Ok(Self {
            seq_profile,
            still_picture,
            reduced_still_picture_header,
            timing_info_present_flag,
            equal_picture_interval,
            decoder_model_info_present_flag,
            buffer_delay_length_minus_1,
            buffer_removal_time_length_minus_1,
            frame_presentation_time_length_minus_1,
            operating_points_cnt_minus_1,
            operating_point_idc,
            decoder_model_present_for_this_op,
            frame_width_bits_minus_1,
            frame_height_bits_minus_1,
            max_frame_width_minus_1,
            max_frame_height_minus_1,
            frame_id_numbers_present_flag,
            delta_frame_id_length_minus_2,
            additional_frame_id_length_minus_1,
            use_128x128_superblock,
            enable_filter_intra,
            enable_intra_edge_filter,
            enable_interintra_compound: coding_tools.enable_interintra_compound,
            enable_masked_compound: coding_tools.enable_masked_compound,
            enable_warped_motion: coding_tools.enable_warped_motion,
            enable_dual_filter: coding_tools.enable_dual_filter,
            enable_order_hint: coding_tools.enable_order_hint,
            enable_jnt_comp: coding_tools.enable_jnt_comp,
            enable_ref_frame_mvs: coding_tools.enable_ref_frame_mvs,
            seq_force_screen_content_tools: coding_tools.seq_force_screen_content_tools,
            seq_force_integer_mv: coding_tools.seq_force_integer_mv,
            order_hint_bits: coding_tools.order_hint_bits,
            enable_superres,
            enable_cdef,
            enable_restoration,
            bit_depth: color_config.bit_depth,
            mono_chrome: color_config.mono_chrome,
            num_planes: color_config.num_planes,
            subsampling_x: color_config.subsampling_x,
            subsampling_y: color_config.subsampling_y,
            color_range: color_config.color_range,
            separate_uv_delta_q: color_config.separate_uv_delta_q,
            film_grain_params_present,
            fg_flag_bit,
        })
    }

    pub(crate) fn subsampling(&self) -> Subsampling {
        if self.mono_chrome {
            Subsampling::Yuv400
        } else if self.subsampling_x && self.subsampling_y {
            Subsampling::Yuv420
        } else if self.subsampling_x {
            Subsampling::Yuv422
        } else {
            Subsampling::Yuv444
        }
    }

    pub(crate) fn info(&self) -> SequenceInfo {
        SequenceInfo {
            seq_profile: self.seq_profile,
            bit_depth: self.bit_depth,
            subsampling: self.subsampling(),
            mono_chrome: self.mono_chrome,
            color_range: self.color_range,
            max_width: self.max_frame_width_minus_1 + 1,
            max_height: self.max_frame_height_minus_1 + 1,
            film_grain_params_present: self.film_grain_params_present,
        }
    }

    /// Patches `film_grain_params_present` to `1` in place without changing payload length.
    pub(crate) fn patch_film_grain_present(&self, payload: &[u8]) -> Vec<u8> {
        let mut patched = payload.to_vec();
        let byte_idx = self.fg_flag_bit >> 3;
        let bit_mask = 1u8 << (7 - (self.fg_flag_bit & 7));
        patched[byte_idx] |= bit_mask;
        patched
    }

    /// Verifies a repeated sequence header does not change stream geometry or color format.
    pub(crate) fn check_compatible(&self, other: &Self) -> Result<(), Av1FgsError> {
        if self.max_frame_width_minus_1 != other.max_frame_width_minus_1
            || self.max_frame_height_minus_1 != other.max_frame_height_minus_1
        {
            return Err(Av1FgsError::UnsupportedSequenceChange(format!(
                "max dimensions changed from {}x{} to {}x{}",
                self.max_frame_width_minus_1 + 1,
                self.max_frame_height_minus_1 + 1,
                other.max_frame_width_minus_1 + 1,
                other.max_frame_height_minus_1 + 1,
            )));
        }

        if self.bit_depth != other.bit_depth {
            return Err(Av1FgsError::UnsupportedSequenceChange(format!(
                "bit depth changed from {} to {}",
                self.bit_depth, other.bit_depth
            )));
        }

        if self.subsampling() != other.subsampling() {
            return Err(Av1FgsError::UnsupportedSequenceChange(format!(
                "subsampling changed from {:?} to {:?}",
                self.subsampling(),
                other.subsampling()
            )));
        }

        if self.color_range != other.color_range {
            return Err(Av1FgsError::UnsupportedSequenceChange(format!(
                "color_range changed from {} to {}",
                self.color_range, other.color_range
            )));
        }

        Ok(())
    }
}

struct CodingTools {
    enable_interintra_compound: bool,
    enable_masked_compound: bool,
    enable_warped_motion: bool,
    enable_dual_filter: bool,
    enable_order_hint: bool,
    enable_jnt_comp: bool,
    enable_ref_frame_mvs: bool,
    seq_force_screen_content_tools: u8,
    seq_force_integer_mv: u8,
    order_hint_bits: u8,
}

fn parse_coding_tools(
    reader: &mut BitReader<'_>,
    reduced_still_picture_header: bool,
) -> Result<CodingTools, Av1FgsError> {
    if reduced_still_picture_header {
        return Ok(CodingTools {
            enable_interintra_compound: false,
            enable_masked_compound: false,
            enable_warped_motion: false,
            enable_dual_filter: false,
            enable_order_hint: false,
            enable_jnt_comp: false,
            enable_ref_frame_mvs: false,
            seq_force_screen_content_tools: SELECT_SCREEN_CONTENT_TOOLS,
            seq_force_integer_mv: SELECT_INTEGER_MV,
            order_hint_bits: 0,
        });
    }

    let enable_interintra_compound = reader.read_bool()?;
    let enable_masked_compound = reader.read_bool()?;
    let enable_warped_motion = reader.read_bool()?;
    let enable_dual_filter = reader.read_bool()?;
    let enable_order_hint = reader.read_bool()?;

    let (enable_jnt_comp, enable_ref_frame_mvs) = if enable_order_hint {
        (reader.read_bool()?, reader.read_bool()?)
    } else {
        (false, false)
    };

    let seq_force_screen_content_tools = read_force_screen_content_tools(reader)?;
    let seq_force_integer_mv = read_force_integer_mv(reader, seq_force_screen_content_tools)?;

    let order_hint_bits = if enable_order_hint {
        reader.read_bits(3)? as u8 + 1
    } else {
        0
    };

    Ok(CodingTools {
        enable_interintra_compound,
        enable_masked_compound,
        enable_warped_motion,
        enable_dual_filter,
        enable_order_hint,
        enable_jnt_comp,
        enable_ref_frame_mvs,
        seq_force_screen_content_tools,
        seq_force_integer_mv,
        order_hint_bits,
    })
}

fn read_decoder_model_present(
    reader: &mut BitReader<'_>,
    decoder_model_info_present_flag: bool,
    buffer_delay_length_minus_1: u8,
) -> Result<bool, Av1FgsError> {
    if !decoder_model_info_present_flag {
        return Ok(false);
    }

    let present = reader.read_bool()?;
    if present {
        let delay_bits = buffer_delay_length_minus_1 + 1;
        let _decoder_buffer_delay = reader.read_bits(delay_bits)?;
        let _encoder_buffer_delay = reader.read_bits(delay_bits)?;
        let _low_delay_mode_flag = reader.read_bool()?;
    }

    Ok(present)
}

fn read_force_screen_content_tools(reader: &mut BitReader<'_>) -> Result<u8, Av1FgsError> {
    if reader.read_bool()? {
        return Ok(SELECT_SCREEN_CONTENT_TOOLS);
    }

    reader.read_bit()
}

fn read_force_integer_mv(
    reader: &mut BitReader<'_>,
    seq_force_screen_content_tools: u8,
) -> Result<u8, Av1FgsError> {
    if seq_force_screen_content_tools == 0 || reader.read_bool()? {
        return Ok(SELECT_INTEGER_MV);
    }

    reader.read_bit()
}

struct ColorConfig {
    bit_depth: u8,
    mono_chrome: bool,
    num_planes: u8,
    subsampling_x: bool,
    subsampling_y: bool,
    color_range: bool,
    separate_uv_delta_q: bool,
}

/// Parses AV1 §5.5.2 `color_config()`.
fn parse_color_config(reader: &mut BitReader<'_>, seq_profile: u8) -> Result<ColorConfig, Av1FgsError> {
    let bit_depth = parse_bit_depth(reader, seq_profile)?;
    let mono_chrome = if seq_profile == 1 {
        false
    } else {
        reader.read_bool()?
    };

    let num_planes = if mono_chrome { 1 } else { 3 };

    let (color_primaries, transfer_characteristics, matrix_coefficients) = if reader.read_bool()? {
        (reader.read_bits(8)?, reader.read_bits(8)?, reader.read_bits(8)?)
    } else {
        (CP_UNSPECIFIED, TC_UNSPECIFIED, MC_UNSPECIFIED)
    };

    if mono_chrome {
        let color_range = reader.read_bool()?;
        return Ok(ColorConfig {
            bit_depth,
            mono_chrome,
            num_planes,
            subsampling_x: true,
            subsampling_y: true,
            color_range,
            separate_uv_delta_q: false,
        });
    }

    if color_primaries == CP_BT_709
        && transfer_characteristics == TC_SRGB
        && matrix_coefficients == MC_IDENTITY
    {
        let separate_uv_delta_q = reader.read_bool()?;
        return Ok(ColorConfig {
            bit_depth,
            mono_chrome,
            num_planes,
            subsampling_x: false,
            subsampling_y: false,
            color_range: true,
            separate_uv_delta_q,
        });
    }

    let color_range = reader.read_bool()?;
    let (subsampling_x, subsampling_y) = parse_subsampling(reader, seq_profile, bit_depth)?;
    if subsampling_x && subsampling_y {
        let _chroma_sample_position = reader.read_bits(2)?;
    }
    let separate_uv_delta_q = reader.read_bool()?;

    Ok(ColorConfig {
        bit_depth,
        mono_chrome,
        num_planes,
        subsampling_x,
        subsampling_y,
        color_range,
        separate_uv_delta_q,
    })
}

fn parse_bit_depth(reader: &mut BitReader<'_>, seq_profile: u8) -> Result<u8, Av1FgsError> {
    let high_bitdepth = reader.read_bool()?;
    if !high_bitdepth {
        return Ok(8);
    }

    if seq_profile == 2 && reader.read_bool()? {
        return Ok(12);
    }

    Ok(10)
}

fn parse_subsampling(
    reader: &mut BitReader<'_>,
    seq_profile: u8,
    bit_depth: u8,
) -> Result<(bool, bool), Av1FgsError> {
    match seq_profile {
        0 => Ok((true, true)),
        1 => Ok((false, false)),
        _ if bit_depth == 12 => {
            let subsampling_x = reader.read_bool()?;
            let subsampling_y = if subsampling_x { reader.read_bool()? } else { false };
            Ok((subsampling_x, subsampling_y))
        },
        _ => Ok((true, false)),
    }
}
