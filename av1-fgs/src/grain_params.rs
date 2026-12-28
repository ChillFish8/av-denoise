use crate::bitstream::{BitReader, BitWriter};
use crate::error::Av1FgsError;
use crate::seq_header::{SequenceHeader, SequenceInfo};

const MAX_Y_POINTS: usize = 14;
const MAX_CHROMA_POINTS: usize = 10;
const DUMMY_420_ZERO_POINTS: [(u8, u8); 2] = [(0, 0), (255, 0)];

/// Chroma film grain parameters for non-monochrome AV1 streams (AV1 §5.9.30).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChromaGrainParams {
    /// Whether chroma planes derive their scaling LUT from the luma scaling points.
    pub chroma_scaling_from_luma: bool,
    /// Cb `(chroma_knot, scaling)` pairs (`0..=10` knots, strictly ascending keys).
    pub cb_points: Vec<(u8, u8)>,
    /// Cr `(chroma_knot, scaling)` pairs (`0..=10` knots, strictly ascending keys).
    pub cr_points: Vec<(u8, u8)>,
    /// Quantized Cb autoregressive coefficients (`-128..=127`).
    ///
    /// Length is `num_pos_luma` (`2 * lag * (lag + 1)`) when `luma_points` is empty,
    /// or `num_pos_luma + 1` (trailing luma cross-coefficient) when `luma_points` is non-empty.
    pub cb_ar_coeffs: Vec<i8>,
    /// Quantized Cr autoregressive coefficients (`-128..=127`), same length rule as `cb_ar_coeffs`.
    pub cr_ar_coeffs: Vec<i8>,
    /// Cb scaling input multiplier (`0..=255`).
    pub cb_mult: u8,
    /// Cb luma-to-chroma scaling multiplier (`0..=255`).
    pub cb_luma_mult: u8,
    /// Cb scaling input offset (`0..=511`).
    pub cb_offset: u16,
    /// Cr scaling input multiplier (`0..=255`).
    pub cr_mult: u8,
    /// Cr luma-to-chroma scaling multiplier (`0..=255`).
    pub cr_luma_mult: u8,
    /// Cr scaling input offset (`0..=511`).
    pub cr_offset: u16,
}

impl ChromaGrainParams {
    /// Default AV1 chroma scaling multiplier.
    pub const DEFAULT_MULT: u8 = 128;
    /// Default AV1 luma-to-chroma scaling multiplier.
    pub const DEFAULT_LUMA_MULT: u8 = 192;
    /// Default AV1 chroma scaling input offset.
    pub const DEFAULT_OFFSET: u16 = 256;

    /// Returns `true` when chroma scaling is disabled or both Cb and Cr scaling points are all zero.
    pub fn is_zero(&self) -> bool {
        if self.chroma_scaling_from_luma {
            return false;
        }

        points_all_zero(&self.cb_points) && points_all_zero(&self.cr_points)
    }
}

/// Complete AV1 §5.9.30 `film_grain_params()` specification emitted for a single frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilmGrainParams {
    /// 16-bit PRNG seed for AV1 grain template synthesis.
    pub seed: u16,
    /// AR coefficient lag (`0..=3`).
    pub ar_coeff_lag: u8,
    /// AR coefficient right shift (`6..=9`, encoded as `ar_coeff_shift_minus_6`).
    pub ar_shift: u8,
    /// Scaling lookup right shift (`8..=11`, encoded as `grain_scaling_minus_8`).
    pub scaling_shift: u8,
    /// Initial Gaussian template shift (`0..=3`, AV1 §7.18.3.3).
    pub grain_scale_shift: u8,
    /// Whether AV1 block overlap filtering is enabled (`overlap_flag`).
    pub overlap_flag: bool,
    /// Luma `(luma_knot, scaling)` pairs (`0..=14` knots, strictly ascending keys).
    pub luma_points: Vec<(u8, u8)>,
    /// Quantized luma autoregressive coefficients (`-128..=127`), length `2 * lag * (lag + 1)`
    /// when `luma_points` is non-empty.
    pub luma_ar_coeffs: Vec<i8>,
    /// Optional chroma grain parameters (`None` disables chroma synthesis).
    pub chroma: Option<ChromaGrainParams>,
}

impl FilmGrainParams {
    /// Returns `true` when all luma and chroma scaling points are zero.
    pub fn is_zero(&self) -> bool {
        self.is_zero_with_mono(false)
    }

    /// Returns `true` when all planes active for `seq` have zero grain scaling.
    pub fn is_zero_for_sequence(&self, seq: &SequenceInfo) -> bool {
        self.is_zero_with_mono(seq.mono_chrome)
    }

    pub(crate) fn is_zero_for_seq(&self, seq: &SequenceHeader) -> bool {
        self.is_zero_with_mono(seq.mono_chrome)
    }

    fn is_zero_with_mono(&self, mono_chrome: bool) -> bool {
        let luma_active = !points_all_zero(&self.luma_points);
        if mono_chrome {
            return !luma_active;
        }

        let cfl_requested = self
            .chroma
            .as_ref()
            .is_some_and(|chroma| chroma.chroma_scaling_from_luma);
        if cfl_requested {
            return !luma_active;
        }

        let cb_active = self
            .chroma
            .as_ref()
            .is_some_and(|chroma| !points_all_zero(&chroma.cb_points));
        let cr_active = self
            .chroma
            .as_ref()
            .is_some_and(|chroma| !points_all_zero(&chroma.cr_points));

        !luma_active && !cb_active && !cr_active
    }
}

/// Number of luma autoregressive coefficients for an AV1 `ar_coeff_lag` (`0..=3`).
pub(crate) const fn num_pos_luma(ar_coeff_lag: u8) -> usize {
    let lag = ar_coeff_lag as usize;
    2 * lag * (lag + 1)
}

fn points_all_zero(points: &[(u8, u8)]) -> bool {
    points.iter().all(|&(_, scaling)| scaling == 0)
}

/// Summary of an existing `film_grain_params()` block parsed from an AV1 frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParsedGrainSummary {
    pub(crate) seed: u16,
    pub(crate) update_grain: bool,
    pub(crate) ar_coeff_lag: u8,
    pub(crate) chroma_scaling_from_luma: bool,
    pub(crate) overlap_flag: bool,
    pub(crate) num_y_points: u8,
    pub(crate) num_cb_points: u8,
    pub(crate) num_cr_points: u8,
    pub(crate) scaling_shift: u8,
    pub(crate) ar_shift: u8,
    pub(crate) grain_scale_shift: u8,
    pub(crate) cb_mult: Option<u8>,
    pub(crate) cb_luma_mult: Option<u8>,
    pub(crate) cb_offset: Option<u16>,
    pub(crate) cr_mult: Option<u8>,
    pub(crate) cr_luma_mult: Option<u8>,
    pub(crate) cr_offset: Option<u16>,
    pub(crate) clip_to_restricted_range: bool,
}

/// Full decoded result of an AV1 §5.9.30 `film_grain_params()` block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ParsedFullGrain {
    /// `apply_grain == 0`.
    None,
    /// `apply_grain == 1` with `update_grain == 0`, inheriting parameters from `ref_idx`.
    Ref { seed: u16, ref_idx: usize },
    /// `apply_grain == 1` with `update_grain == 1`.
    Full(FilmGrainParams),
}

/// Parses and consumes an AV1 §5.9.30 `film_grain_params()` syntax structure.
///
/// Returns `Ok(None)` when `apply_grain == 0`, or `Ok(Some(summary))` when `apply_grain == 1`.
pub(crate) fn parse_film_grain_params(
    reader: &mut BitReader<'_>,
    seq: &SequenceHeader,
    is_inter: bool,
) -> Result<Option<ParsedGrainSummary>, Av1FgsError> {
    let apply_grain = reader.read_bool()?;
    if !apply_grain {
        return Ok(None);
    }

    let seed = reader.read_bits(16)? as u16;
    let update_grain = if is_inter { reader.read_bool()? } else { true };
    if !update_grain {
        let _film_grain_params_ref_idx = reader.read_bits(3)?;
        return Ok(Some(ParsedGrainSummary {
            seed,
            update_grain: false,
            ar_coeff_lag: 0,
            chroma_scaling_from_luma: false,
            overlap_flag: false,
            num_y_points: 0,
            num_cb_points: 0,
            num_cr_points: 0,
            scaling_shift: 8,
            ar_shift: 6,
            grain_scale_shift: 0,
            cb_mult: None,
            cb_luma_mult: None,
            cb_offset: None,
            cr_mult: None,
            cr_luma_mult: None,
            cr_offset: None,
            clip_to_restricted_range: false,
        }));
    }

    let num_y_points = reader.read_bits(4)? as u8;
    if usize::from(num_y_points) > MAX_Y_POINTS {
        return Err(Av1FgsError::InvalidBitstream(format!(
            "num_y_points {num_y_points} exceeds maximum {MAX_Y_POINTS}"
        )));
    }

    for _ in 0..num_y_points {
        let _point_y_value = reader.read_bits(8)?;
        let _point_y_scaling = reader.read_bits(8)?;
    }

    let chroma_scaling_from_luma = if seq.mono_chrome {
        false
    } else {
        reader.read_bool()?
    };
    let (num_cb_points, num_cr_points) =
        skip_chroma_scaling_points(reader, seq, chroma_scaling_from_luma, num_y_points)?;

    let grain_scaling_minus_8 = reader.read_bits(2)? as u8;
    let ar_coeff_lag = reader.read_bits(2)? as u8;
    let pos_luma = num_pos_luma(ar_coeff_lag);
    let pos_chroma = if num_y_points > 0 {
        for _ in 0..pos_luma {
            let _coeff = reader.read_bits(8)?;
        }

        pos_luma + 1
    } else {
        pos_luma
    };

    if chroma_scaling_from_luma || num_cb_points > 0 {
        for _ in 0..pos_chroma {
            let _coeff = reader.read_bits(8)?;
        }
    }

    if chroma_scaling_from_luma || num_cr_points > 0 {
        for _ in 0..pos_chroma {
            let _coeff = reader.read_bits(8)?;
        }
    }

    let ar_coeff_shift_minus_6 = reader.read_bits(2)? as u8;
    let grain_scale_shift = reader.read_bits(2)? as u8;

    let (cb_mult, cb_luma_mult, cb_offset) = if num_cb_points > 0 {
        (
            Some(reader.read_bits(8)? as u8),
            Some(reader.read_bits(8)? as u8),
            Some(reader.read_bits(9)? as u16),
        )
    } else {
        (None, None, None)
    };

    let (cr_mult, cr_luma_mult, cr_offset) = if num_cr_points > 0 {
        (
            Some(reader.read_bits(8)? as u8),
            Some(reader.read_bits(8)? as u8),
            Some(reader.read_bits(9)? as u16),
        )
    } else {
        (None, None, None)
    };

    let overlap_flag = reader.read_bool()?;
    let clip_to_restricted_range = reader.read_bool()?;

    Ok(Some(ParsedGrainSummary {
        seed,
        update_grain: true,
        ar_coeff_lag,
        chroma_scaling_from_luma,
        overlap_flag,
        num_y_points,
        num_cb_points,
        num_cr_points,
        scaling_shift: grain_scaling_minus_8 + 8,
        ar_shift: ar_coeff_shift_minus_6 + 6,
        grain_scale_shift,
        cb_mult,
        cb_luma_mult,
        cb_offset,
        cr_mult,
        cr_luma_mult,
        cr_offset,
        clip_to_restricted_range,
    }))
}

/// Parses an AV1 §5.9.30 `film_grain_params()` block into full [FilmGrainParams].
pub(crate) fn parse_film_grain_params_full(
    reader: &mut BitReader<'_>,
    seq: &SequenceHeader,
    is_inter: bool,
) -> Result<ParsedFullGrain, Av1FgsError> {
    let apply_grain = reader.read_bool()?;
    if !apply_grain {
        return Ok(ParsedFullGrain::None);
    }

    let seed = reader.read_bits(16)? as u16;
    let update_grain = if is_inter { reader.read_bool()? } else { true };
    if !update_grain {
        let ref_idx = reader.read_bits(3)? as usize;
        return Ok(ParsedFullGrain::Ref { seed, ref_idx });
    }

    let luma_points = read_scaling_points(reader, MAX_Y_POINTS, "num_y_points")?;
    let chroma_scaling_from_luma = if seq.mono_chrome {
        false
    } else {
        reader.read_bool()?
    };

    let (cb_points, cr_points) = if seq.mono_chrome
        || chroma_scaling_from_luma
        || (seq.subsampling_x && seq.subsampling_y && luma_points.is_empty())
    {
        (Vec::new(), Vec::new())
    } else {
        let cb = read_scaling_points(reader, MAX_CHROMA_POINTS, "num_cb_points")?;
        let cr = read_scaling_points(reader, MAX_CHROMA_POINTS, "num_cr_points")?;
        (cb, cr)
    };

    let grain_scaling_minus_8 = reader.read_bits(2)? as u8;
    let ar_coeff_lag = reader.read_bits(2)? as u8;
    let pos_luma = num_pos_luma(ar_coeff_lag);
    let pos_chroma = pos_luma + usize::from(!luma_points.is_empty());

    let luma_ar_coeffs = if !luma_points.is_empty() {
        read_ar_coeffs(reader, pos_luma)?
    } else {
        Vec::new()
    };

    let cb_ar_coeffs = if chroma_scaling_from_luma || !cb_points.is_empty() {
        read_ar_coeffs(reader, pos_chroma)?
    } else {
        Vec::new()
    };

    let cr_ar_coeffs = if chroma_scaling_from_luma || !cr_points.is_empty() {
        read_ar_coeffs(reader, pos_chroma)?
    } else {
        Vec::new()
    };

    let ar_coeff_shift_minus_6 = reader.read_bits(2)? as u8;
    let grain_scale_shift = reader.read_bits(2)? as u8;

    let (cb_mult, cb_luma_mult, cb_offset) = if !cb_points.is_empty() {
        (
            reader.read_bits(8)? as u8,
            reader.read_bits(8)? as u8,
            reader.read_bits(9)? as u16,
        )
    } else {
        (
            ChromaGrainParams::DEFAULT_MULT,
            ChromaGrainParams::DEFAULT_LUMA_MULT,
            ChromaGrainParams::DEFAULT_OFFSET,
        )
    };

    let (cr_mult, cr_luma_mult, cr_offset) = if !cr_points.is_empty() {
        (
            reader.read_bits(8)? as u8,
            reader.read_bits(8)? as u8,
            reader.read_bits(9)? as u16,
        )
    } else {
        (
            ChromaGrainParams::DEFAULT_MULT,
            ChromaGrainParams::DEFAULT_LUMA_MULT,
            ChromaGrainParams::DEFAULT_OFFSET,
        )
    };

    let overlap_flag = reader.read_bool()?;
    let _clip_to_restricted_range = reader.read_bool()?;

    let chroma =
        if seq.mono_chrome || (!chroma_scaling_from_luma && cb_points.is_empty() && cr_points.is_empty()) {
            None
        } else {
            Some(ChromaGrainParams {
                chroma_scaling_from_luma,
                cb_points,
                cr_points,
                cb_ar_coeffs,
                cr_ar_coeffs,
                cb_mult,
                cb_luma_mult,
                cb_offset,
                cr_mult,
                cr_luma_mult,
                cr_offset,
            })
        };

    Ok(ParsedFullGrain::Full(FilmGrainParams {
        seed,
        ar_coeff_lag,
        ar_shift: ar_coeff_shift_minus_6 + 6,
        scaling_shift: grain_scaling_minus_8 + 8,
        grain_scale_shift,
        overlap_flag,
        luma_points,
        luma_ar_coeffs,
        chroma,
    }))
}

/// Serializes an AV1 §5.9.30 `film_grain_params()` syntax structure into `writer`.
///
/// Emits `apply_grain = 0` when `params` is `None` or all enabled planes are zero. When active,
/// always emits `update_grain = 1` (for inter frames) and automatically inserts minimal 2-point
/// zero curves on 4:2:0 streams when luma points are empty with active chroma or when only one
/// chroma plane is active (`(num_cb_points == 0) == (num_cr_points == 0)`).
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

    let cfl_requested = grain
        .chroma
        .as_ref()
        .is_some_and(|chroma| chroma.chroma_scaling_from_luma);
    let cb_active = !cfl_requested
        && grain
            .chroma
            .as_ref()
            .is_some_and(|chroma| !points_all_zero(&chroma.cb_points));
    let cr_active = !cfl_requested
        && grain
            .chroma
            .as_ref()
            .is_some_and(|chroma| !points_all_zero(&chroma.cr_points));

    let is_420 = !seq.mono_chrome && seq.subsampling_x && seq.subsampling_y;
    let cfl = !seq.mono_chrome && cfl_requested;
    let write_cb_active = !seq.mono_chrome && cb_active;
    let write_cr_active = !seq.mono_chrome && cr_active;

    // In 4:2:0 with chroma_scaling_from_luma == 0, AV1 decoders (libaom, dav1d) require both
    // chroma planes to have scaling points or neither. Emit a 2-point zero curve for an inactive
    // peer plane so it receives zero grain while keeping the stream conformant.
    let need_420_dummy_cb = is_420 && !cfl && !write_cb_active && write_cr_active;
    let need_420_dummy_cr = is_420 && !cfl && write_cb_active && !write_cr_active;

    let need_420_dummy_y =
        is_420 && !cfl && (write_cb_active || write_cr_active) && grain.luma_points.is_empty();

    debug_assert!(
        grain.luma_points.len() <= MAX_Y_POINTS,
        "luma_points length {} exceeds maximum {MAX_Y_POINTS}",
        grain.luma_points.len()
    );
    debug_assert!(
        knots_strictly_ascending(&grain.luma_points),
        "luma_points knots must be strictly ascending"
    );

    let emitted_y_points = if need_420_dummy_y {
        &DUMMY_420_ZERO_POINTS[..]
    } else {
        &grain.luma_points[..grain.luma_points.len().min(MAX_Y_POINTS)]
    };
    write_scaling_points(writer, emitted_y_points);

    if !seq.mono_chrome {
        writer.write_bool(cfl);
        let can_code_chroma_points =
            !cfl && !(seq.subsampling_x && seq.subsampling_y && emitted_y_points.is_empty());
        if can_code_chroma_points {
            let cb_slice = resolve_chroma_slice(
                grain.chroma.as_ref().map(|chroma| chroma.cb_points.as_slice()),
                write_cb_active,
                need_420_dummy_cb,
            );
            let cr_slice = resolve_chroma_slice(
                grain.chroma.as_ref().map(|chroma| chroma.cr_points.as_slice()),
                write_cr_active,
                need_420_dummy_cr,
            );
            debug_assert!(
                knots_strictly_ascending(cb_slice),
                "cb_points knots must be strictly ascending"
            );
            debug_assert!(
                knots_strictly_ascending(cr_slice),
                "cr_points knots must be strictly ascending"
            );
            write_scaling_points(writer, cb_slice);
            write_scaling_points(writer, cr_slice);
        }
    }

    debug_assert!(
        (8..=11).contains(&grain.scaling_shift),
        "scaling_shift {} out of range 8..=11",
        grain.scaling_shift
    );
    debug_assert!(
        grain.ar_coeff_lag <= 3,
        "ar_coeff_lag {} out of range 0..=3",
        grain.ar_coeff_lag
    );

    let lag = grain.ar_coeff_lag.min(3);
    writer.write_bits(u32::from(grain.scaling_shift.clamp(8, 11) - 8), 2);
    writer.write_bits(u32::from(lag), 2);

    let pos_luma = num_pos_luma(lag);
    if !emitted_y_points.is_empty() {
        if need_420_dummy_y {
            write_zero_ar_coeffs(writer, pos_luma);
        } else {
            debug_assert_eq!(
                grain.luma_ar_coeffs.len(),
                pos_luma,
                "luma_ar_coeffs length must equal num_pos_luma({lag}) = {pos_luma}"
            );
            write_ar_coeffs(writer, &grain.luma_ar_coeffs, pos_luma, false);
        }
    }

    let pos_chroma = pos_luma + usize::from(!emitted_y_points.is_empty());
    if !seq.mono_chrome
        && let Some(chroma) = grain.chroma.as_ref()
    {
        if need_420_dummy_cb {
            write_zero_ar_coeffs(writer, pos_chroma);
        } else if cfl || write_cb_active {
            write_ar_coeffs(writer, &chroma.cb_ar_coeffs, pos_chroma, need_420_dummy_y);
        }

        if need_420_dummy_cr {
            write_zero_ar_coeffs(writer, pos_chroma);
        } else if cfl || write_cr_active {
            write_ar_coeffs(writer, &chroma.cr_ar_coeffs, pos_chroma, need_420_dummy_y);
        }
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

    if !seq.mono_chrome
        && let Some(chroma) = grain.chroma.as_ref()
    {
        write_chroma_scaling_params(
            writer,
            chroma,
            write_cb_active,
            need_420_dummy_cb,
            write_cr_active,
            need_420_dummy_cr,
        );
    }

    writer.write_bool(grain.overlap_flag);
    writer.write_bool(!seq.color_range);
}

fn write_scaling_points(writer: &mut BitWriter, points: &[(u8, u8)]) {
    writer.write_bits(points.len() as u32, 4);
    for &(val, scaling) in points {
        writer.write_bits(u32::from(val), 8);
        writer.write_bits(u32::from(scaling), 8);
    }
}

fn write_zero_ar_coeffs(writer: &mut BitWriter, count: usize) {
    for _ in 0..count {
        writer.write_bits(128, 8);
    }
}

fn write_ar_coeffs(writer: &mut BitWriter, coeffs: &[i8], count: usize, force_zero_last: bool) {
    for i in 0..count {
        let coeff = if force_zero_last && i + 1 == count {
            0i8
        } else {
            coeffs.get(i).copied().unwrap_or(0)
        };
        writer.write_bits(u32::from((i16::from(coeff) + 128) as u8), 8);
    }
}

fn resolve_chroma_slice(points: Option<&[(u8, u8)]>, active: bool, need_dummy: bool) -> &[(u8, u8)] {
    if need_dummy {
        return &DUMMY_420_ZERO_POINTS[..];
    }

    if !active {
        return &[];
    }

    match points {
        Some(pts) => &pts[..pts.len().min(MAX_CHROMA_POINTS)],
        None => &[],
    }
}

fn write_chroma_scaling_params(
    writer: &mut BitWriter,
    chroma: &ChromaGrainParams,
    write_cb_active: bool,
    need_420_dummy_cb: bool,
    write_cr_active: bool,
    need_420_dummy_cr: bool,
) {
    if need_420_dummy_cb {
        writer.write_bits(u32::from(ChromaGrainParams::DEFAULT_MULT), 8);
        writer.write_bits(u32::from(ChromaGrainParams::DEFAULT_LUMA_MULT), 8);
        writer.write_bits(u32::from(ChromaGrainParams::DEFAULT_OFFSET), 9);
    } else if write_cb_active {
        writer.write_bits(u32::from(chroma.cb_mult), 8);
        writer.write_bits(u32::from(chroma.cb_luma_mult), 8);
        writer.write_bits(u32::from(chroma.cb_offset.min(511)), 9);
    }

    if need_420_dummy_cr {
        writer.write_bits(u32::from(ChromaGrainParams::DEFAULT_MULT), 8);
        writer.write_bits(u32::from(ChromaGrainParams::DEFAULT_LUMA_MULT), 8);
        writer.write_bits(u32::from(ChromaGrainParams::DEFAULT_OFFSET), 9);
    } else if write_cr_active {
        writer.write_bits(u32::from(chroma.cr_mult), 8);
        writer.write_bits(u32::from(chroma.cr_luma_mult), 8);
        writer.write_bits(u32::from(chroma.cr_offset.min(511)), 9);
    }
}

fn knots_strictly_ascending(points: &[(u8, u8)]) -> bool {
    points.windows(2).all(|pair| pair[1].0 > pair[0].0)
}

fn read_scaling_points(
    reader: &mut BitReader<'_>,
    max_points: usize,
    field_name: &str,
) -> Result<Vec<(u8, u8)>, Av1FgsError> {
    let count = reader.read_bits(4)? as usize;
    if count > max_points {
        return Err(Av1FgsError::InvalidBitstream(format!(
            "{field_name} {count} exceeds maximum {max_points}"
        )));
    }

    let mut points: Vec<(u8, u8)> = Vec::with_capacity(count);
    for i in 0..count {
        let val = reader.read_bits(8)? as u8;
        let scaling = reader.read_bits(8)? as u8;
        if i > 0 && val <= points[i - 1].0 {
            return Err(Av1FgsError::InvalidBitstream(format!(
                "{field_name} knot {val} is not strictly greater than previous knot {}",
                points[i - 1].0
            )));
        }
        points.push((val, scaling));
    }

    Ok(points)
}

fn read_ar_coeffs(reader: &mut BitReader<'_>, count: usize) -> Result<Vec<i8>, Av1FgsError> {
    let mut coeffs = Vec::with_capacity(count);
    for _ in 0..count {
        let raw = reader.read_bits(8)? as i16;
        coeffs.push((raw - 128) as i8);
    }

    Ok(coeffs)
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
    if usize::from(num_cb) > MAX_CHROMA_POINTS {
        return Err(Av1FgsError::InvalidBitstream(format!(
            "num_cb_points {num_cb} exceeds maximum {MAX_CHROMA_POINTS}"
        )));
    }

    for _ in 0..num_cb {
        let _val = reader.read_bits(8)?;
        let _scaling = reader.read_bits(8)?;
    }

    let num_cr = reader.read_bits(4)? as u8;
    if usize::from(num_cr) > MAX_CHROMA_POINTS {
        return Err(Av1FgsError::InvalidBitstream(format!(
            "num_cr_points {num_cr} exceeds maximum {MAX_CHROMA_POINTS}"
        )));
    }

    for _ in 0..num_cr {
        let _val = reader.read_bits(8)?;
        let _scaling = reader.read_bits(8)?;
    }

    Ok((num_cb, num_cr))
}
