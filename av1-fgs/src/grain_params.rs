use crate::bitstream::{BitReader, BitWriter};
use crate::error::Av1FgsError;
use crate::seq_header::SequenceHeader;

const CHROMA_MULT: u32 = 128;
const CHROMA_LUMA_MULT: u32 = 192;
const CHROMA_OFFSET: u32 = 256;

/// Chroma film grain parameters for 4:2:0/4:2:2/4:4:4 AV1 streams (lag-3 AR, 5 scaling knots).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChromaGrainParams {
    /// Cb `(luma_knot, scaling)` pairs (5 knots).
    pub cb_points: [(u8, u8); 5],
    /// Cr `(luma_knot, scaling)` pairs (5 knots).
    pub cr_points: [(u8, u8); 5],
    /// Quantized lag-3 Cb autoregressive coefficients (`-128..=127`).
    pub cb_ar_coeffs: [i8; 24],
    /// Quantized lag-3 Cr autoregressive coefficients (`-128..=127`).
    pub cr_ar_coeffs: [i8; 24],
}

impl ChromaGrainParams {
    /// Returns `true` when both Cb and Cr scaling points are all zero.
    pub fn is_zero(&self) -> bool {
        self.cb_points.iter().all(|&(_, scaling)| scaling == 0)
            && self.cr_points.iter().all(|&(_, scaling)| scaling == 0)
    }
}

/// Complete AV1 `film_grain_params()` specification emitted for a single frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilmGrainParams {
    /// 16-bit PRNG seed for AV1 grain template synthesis.
    pub seed: u16,
    /// AR coefficient right shift (`6..=9`, encoded as `ar_coeff_shift_minus_6`).
    pub ar_shift: u8,
    /// Scaling lookup right shift (`8..=11`, encoded as `grain_scaling_minus_8`).
    pub scaling_shift: u8,
    /// Initial Gaussian template shift (`0..=3`, AV1 §7.18.3.3).
    pub grain_scale_shift: u8,
    /// Luma `(luma_knot, scaling)` pairs (5 knots).
    pub luma_points: [(u8, u8); 5],
    /// Quantized lag-3 luma autoregressive coefficients (`-128..=127`).
    pub luma_ar_coeffs: [i8; 24],
    /// Optional chroma grain parameters (`None` disables chroma synthesis).
    pub chroma: Option<ChromaGrainParams>,
}

impl FilmGrainParams {
    /// Returns `true` when all luma and chroma scaling points are zero.
    pub fn is_zero(&self) -> bool {
        let luma_zero = self.luma_points.iter().all(|&(_, scaling)| scaling == 0);
        let chroma_zero = self.chroma.as_ref().is_none_or(ChromaGrainParams::is_zero);
        luma_zero && chroma_zero
    }

    fn is_zero_for_seq(&self, seq: &SequenceHeader) -> bool {
        let luma_zero = self.luma_points.iter().all(|&(_, scaling)| scaling == 0);
        if seq.mono_chrome {
            return luma_zero;
        }
        let chroma_zero = self.chroma.as_ref().is_none_or(ChromaGrainParams::is_zero);
        luma_zero && chroma_zero
    }
}

/// Summary of an existing `film_grain_params()` block parsed from an AV1 frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParsedGrainSummary {
    pub(crate) seed: u16,
    pub(crate) update_grain: bool,
    pub(crate) num_y_points: u8,
    pub(crate) num_cb_points: u8,
    pub(crate) num_cr_points: u8,
    pub(crate) scaling_shift: u8,
    pub(crate) ar_shift: u8,
    pub(crate) grain_scale_shift: u8,
    pub(crate) cb_mult: Option<u8>,
    pub(crate) cb_luma_mult: Option<u8>,
    pub(crate) cb_offset: Option<u16>,
    pub(crate) clip_to_restricted_range: bool,
}

/// Parses and consumes an AV1 §5.9.30 `film_grain_params()` syntax structure.
///
/// Returns `Ok(None)` when `apply_grain == 0`, or `Ok(Some(summary))` when `apply_grain == 1`.
pub(crate) fn parse_film_grain_params(
    r: &mut BitReader<'_>,
    seq: &SequenceHeader,
    is_inter: bool,
) -> Result<Option<ParsedGrainSummary>, Av1FgsError> {
    let apply_grain = r.read_bool()?;
    if !apply_grain {
        return Ok(None);
    }

    let seed = r.read_bits(16)? as u16;
    let update_grain = if is_inter { r.read_bool()? } else { true };
    if !update_grain {
        let _film_grain_params_ref_idx = r.read_bits(3)?;
        return Ok(Some(ParsedGrainSummary {
            seed,
            update_grain: false,
            num_y_points: 0,
            num_cb_points: 0,
            num_cr_points: 0,
            scaling_shift: 8,
            ar_shift: 6,
            grain_scale_shift: 0,
            cb_mult: None,
            cb_luma_mult: None,
            cb_offset: None,
            clip_to_restricted_range: false,
        }));
    }

    let num_y_points = r.read_bits(4)? as u8;
    if num_y_points > 14 {
        return Err(Av1FgsError::InvalidBitstream(format!(
            "num_y_points {num_y_points} exceeds maximum 14"
        )));
    }

    for _ in 0..num_y_points {
        let _point_y_value = r.read_bits(8)?;
        let _point_y_scaling = r.read_bits(8)?;
    }

    let chroma_scaling_from_luma = if seq.mono_chrome { false } else { r.read_bool()? };
    let (num_cb_points, num_cr_points) =
        skip_chroma_scaling_points(r, seq, chroma_scaling_from_luma, num_y_points)?;

    let grain_scaling_minus_8 = r.read_bits(2)? as u8;
    let ar_coeff_lag = r.read_bits(2)?;
    let num_pos_luma = 2 * ar_coeff_lag * (ar_coeff_lag + 1);
    let num_pos_chroma = if num_y_points > 0 {
        for _ in 0..num_pos_luma {
            let _coeff = r.read_bits(8)?;
        }

        num_pos_luma + 1
    } else {
        num_pos_luma
    };

    if chroma_scaling_from_luma || num_cb_points > 0 {
        for _ in 0..num_pos_chroma {
            let _coeff = r.read_bits(8)?;
        }
    }

    if chroma_scaling_from_luma || num_cr_points > 0 {
        for _ in 0..num_pos_chroma {
            let _coeff = r.read_bits(8)?;
        }
    }

    let ar_coeff_shift_minus_6 = r.read_bits(2)? as u8;
    let grain_scale_shift = r.read_bits(2)? as u8;

    let (cb_mult, cb_luma_mult, cb_offset) = if num_cb_points > 0 {
        (
            Some(r.read_bits(8)? as u8),
            Some(r.read_bits(8)? as u8),
            Some(r.read_bits(9)? as u16),
        )
    } else {
        (None, None, None)
    };

    if num_cr_points > 0 {
        let _cr_mult = r.read_bits(8)?;
        let _cr_luma_mult = r.read_bits(8)?;
        let _cr_offset = r.read_bits(9)?;
    }

    let _overlap_flag = r.read_bool()?;
    let clip_to_restricted_range = r.read_bool()?;

    Ok(Some(ParsedGrainSummary {
        seed,
        update_grain: true,
        num_y_points,
        num_cb_points,
        num_cr_points,
        scaling_shift: grain_scaling_minus_8 + 8,
        ar_shift: ar_coeff_shift_minus_6 + 6,
        grain_scale_shift,
        cb_mult,
        cb_luma_mult,
        cb_offset,
        clip_to_restricted_range,
    }))
}

/// Serializes an AV1 §5.9.30 `film_grain_params()` syntax structure into `writer`.
///
/// Emits `apply_grain = 0` when `params` is `None` or all enabled planes are zero. When active,
/// always emits `update_grain = 1` (for inter frames) and `num_y_points = 5` (even if luma
/// scalings are all zero on 4:2:0 streams with active chroma, per AV1 §5.9.30).
pub(crate) fn write_film_grain_params(
    writer: &mut BitWriter,
    params: Option<&FilmGrainParams>,
    seq: &SequenceHeader,
    is_inter: bool,
) {
    let Some(grain) = params.filter(|grain| !grain.is_zero_for_seq(seq)) else {
        writer.write_bool(false);
        return;
    };

    writer.write_bool(true); // apply_grain = 1
    writer.write_bits(u32::from(grain.seed), 16);
    if is_inter {
        writer.write_bool(true); // update_grain = 1
    }

    // Always emit 5 luma points when apply_grain == 1 so 4:2:0 chroma syntax is never omitted.
    writer.write_bits(5, 4);
    for &(val, scaling) in &grain.luma_points {
        writer.write_bits(u32::from(val), 8);
        writer.write_bits(u32::from(scaling), 8);
    }

    let active_chroma = if seq.mono_chrome {
        None
    } else {
        grain.chroma.as_ref().filter(|chroma| !chroma.is_zero())
    };

    if !seq.mono_chrome {
        writer.write_bool(false); // chroma_scaling_from_luma = 0
        if let Some(chroma) = active_chroma {
            writer.write_bits(5, 4);
            for &(val, scaling) in &chroma.cb_points {
                writer.write_bits(u32::from(val), 8);
                writer.write_bits(u32::from(scaling), 8);
            }
            writer.write_bits(5, 4);
            for &(val, scaling) in &chroma.cr_points {
                writer.write_bits(u32::from(val), 8);
                writer.write_bits(u32::from(scaling), 8);
            }
        } else {
            writer.write_bits(0, 4); // num_cb_points = 0
            writer.write_bits(0, 4); // num_cr_points = 0
        }
    }

    debug_assert!(
        (8..=11).contains(&grain.scaling_shift),
        "scaling_shift {} out of range 8..=11",
        grain.scaling_shift
    );
    writer.write_bits(u32::from(grain.scaling_shift.clamp(8, 11) - 8), 2);
    writer.write_bits(3, 2); // ar_coeff_lag = 3

    for &coeff in &grain.luma_ar_coeffs {
        writer.write_bits(u32::from((i16::from(coeff) + 128) as u8), 8);
    }

    if let Some(chroma) = active_chroma {
        for &coeff in &chroma.cb_ar_coeffs {
            writer.write_bits(u32::from((i16::from(coeff) + 128) as u8), 8);
        }
        writer.write_bits(128, 8); // Cb luma cross-coeff = 0
        for &coeff in &chroma.cr_ar_coeffs {
            writer.write_bits(u32::from((i16::from(coeff) + 128) as u8), 8);
        }
        writer.write_bits(128, 8); // Cr luma cross-coeff = 0
    }

    debug_assert!(
        (6..=9).contains(&grain.ar_shift),
        "ar_shift {} out of range 6..=9",
        grain.ar_shift
    );
    debug_assert!(
        grain.grain_scale_shift <= 3,
        "grain_scale_shift {} out of range 0..=3",
        grain.grain_scale_shift
    );
    writer.write_bits(u32::from(grain.ar_shift.clamp(6, 9) - 6), 2);
    writer.write_bits(u32::from(grain.grain_scale_shift.min(3)), 2);

    if active_chroma.is_some() {
        writer.write_bits(CHROMA_MULT, 8);
        writer.write_bits(CHROMA_LUMA_MULT, 8);
        writer.write_bits(CHROMA_OFFSET, 9);
        writer.write_bits(CHROMA_MULT, 8);
        writer.write_bits(CHROMA_LUMA_MULT, 8);
        writer.write_bits(CHROMA_OFFSET, 9);
    }

    writer.write_bool(true); // overlap_flag = 1
    writer.write_bool(!seq.color_range); // clip_to_restricted_range
}

fn skip_chroma_scaling_points(
    reader: &mut BitReader<'_>,
    seq: &SequenceHeader,
    chroma_scaling_from_luma: bool,
    num_y_points: u8,
) -> Result<(u8, u8), Av1FgsError> {
    if seq.mono_chrome
        || chroma_scaling_from_luma
        || (seq.subsampling_x && seq.subsampling_y && num_y_points == 0)
    {
        return Ok((0, 0));
    }

    let num_cb = reader.read_bits(4)? as u8;
    if num_cb > 10 {
        return Err(Av1FgsError::InvalidBitstream(format!(
            "num_cb_points {num_cb} exceeds maximum 10"
        )));
    }

    for _ in 0..num_cb {
        let _val = reader.read_bits(8)?;
        let _scaling = reader.read_bits(8)?;
    }

    let num_cr = reader.read_bits(4)? as u8;
    if num_cr > 10 {
        return Err(Av1FgsError::InvalidBitstream(format!(
            "num_cr_points {num_cr} exceeds maximum 10"
        )));
    }

    for _ in 0..num_cr {
        let _val = reader.read_bits(8)?;
        let _scaling = reader.read_bits(8)?;
    }

    Ok((num_cb, num_cr))
}
