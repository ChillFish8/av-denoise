use std::fs;
use std::path::Path;

use crate::error::Av1FgsError;
use crate::grain_params::{ChromaGrainParams, FilmGrainParams, num_pos_luma};
use crate::rewrite::{FrameGrainMap, IvfIndex};

/// Number of `filmgrn1` timestamp ticks per second (`100 ns` resolution).
pub const GRAIN_TABLE_TICKS_PER_SECOND: u64 = 10_000_000;

const MAX_Y_POINTS: usize = 14;
const MAX_CHROMA_POINTS: usize = 10;

/// One temporal entry from a `filmgrn1` film grain table (`start_ts..end_ts` in 100 ns ticks).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrainTableEntry {
    /// Inclusive start timestamp in 100 ns ticks.
    pub start_ts: u64,
    /// Exclusive end timestamp in 100 ns ticks (`end_ts >= start_ts`).
    pub end_ts: u64,
    /// Resolved film grain parameters for this span, or `None` when `apply_grain == 0`.
    pub params: Option<FilmGrainParams>,
}

/// Parsed AV1 `filmgrn1` film grain table.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GrainTable {
    entries: Vec<GrainTableEntry>,
    sorted_non_overlapping: bool,
}

impl GrainTable {
    /// Parses a standard AV1 `filmgrn1` ASCII grain table from `text`.
    pub fn parse(text: &str) -> Result<Self, Av1FgsError> {
        let stripped = text.strip_prefix('\u{FEFF}').unwrap_or(text);
        let mut saw_header = false;
        let mut entries = Vec::new();
        let mut pending: Option<PendingEntry> = None;
        let mut last_params: Option<FilmGrainParams> = None;
        let mut forbid_body = false;

        for (zero_idx, raw_line) in stripped.lines().enumerate() {
            let line_num = zero_idx + 1;
            let clean = raw_line.split('#').next().unwrap_or("").trim();
            if clean.is_empty() {
                continue;
            }

            if !saw_header {
                if clean != "filmgrn1" {
                    return Err(table_err(
                        line_num,
                        format!("expected 'filmgrn1' header, found '{clean}'"),
                    ));
                }
                saw_header = true;
                continue;
            }

            let mut tokens = clean.split_whitespace();
            let prefix = tokens.next().unwrap_or("");
            match prefix {
                "E" => {
                    if let Some(entry_builder) = pending.take() {
                        let (entry, resolved) = finalize_pending_entry(entry_builder)?;
                        last_params = Some(resolved);
                        entries.push(entry);
                    }

                    let header = parse_entry_header(line_num, tokens)?;
                    if !header.apply_grain {
                        entries.push(GrainTableEntry {
                            start_ts: header.start_ts,
                            end_ts: header.end_ts,
                            params: None,
                        });
                        forbid_body = true;
                    } else if !header.update_params {
                        let Some(mut cloned) = last_params.clone() else {
                            return Err(table_err(
                                line_num,
                                "update_params=0 requires a preceding entry with update_params=1",
                            ));
                        };
                        cloned.seed = header.seed;
                        entries.push(GrainTableEntry {
                            start_ts: header.start_ts,
                            end_ts: header.end_ts,
                            params: Some(cloned),
                        });
                        forbid_body = true;
                    } else {
                        pending = Some(PendingEntry::new(
                            line_num,
                            header.start_ts,
                            header.end_ts,
                            header.seed,
                        ));
                        forbid_body = false;
                    }
                },
                "p" | "sY" | "sCb" | "sCr" | "cY" | "cCb" | "cCr" => {
                    if forbid_body {
                        return Err(table_err(
                            line_num,
                            format!(
                                "unexpected '{prefix}' line after entry with apply_grain=0 or update_params=0"
                            ),
                        ));
                    }

                    let Some(builder) = pending.as_mut() else {
                        return Err(table_err(
                            line_num,
                            format!("'{prefix}' line encountered before any 'E' entry"),
                        ));
                    };
                    apply_entry_line(builder, line_num, prefix, tokens)?;
                },
                _ => {
                    return Err(table_err(line_num, format!("unknown directive '{prefix}'")));
                },
            }
        }

        if !saw_header {
            return Err(table_err(1, "empty grain table; expected 'filmgrn1' header"));
        }

        if let Some(entry_builder) = pending.take() {
            let (entry, _) = finalize_pending_entry(entry_builder)?;
            entries.push(entry);
        }

        let sorted_non_overlapping = entries.windows(2).all(|pair| pair[0].end_ts <= pair[1].start_ts);
        if !sorted_non_overlapping {
            tracing::debug!(
                entries = entries.len(),
                "grain table entries are unsorted or overlapping; using linear first-match lookup"
            );
        }

        Ok(Self {
            entries,
            sorted_non_overlapping,
        })
    }

    /// Reads and parses a `filmgrn1` grain table from `path`.
    pub fn from_file(path: &Path) -> Result<Self, Av1FgsError> {
        let text = fs::read_to_string(path)?;
        Self::parse(&text)
    }

    /// Returns all parsed temporal entries in file order.
    pub fn entries(&self) -> &[GrainTableEntry] {
        &self.entries
    }

    /// Returns the number of entries in this table.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when this table contains no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up the film grain parameters active at `timestamp_ticks` (`100 ns` ticks).
    ///
    /// Uses half-open interval matching (`start_ts <= timestamp_ticks && timestamp_ticks < end_ts`).
    pub fn lookup(&self, timestamp_ticks: u64) -> Option<&FilmGrainParams> {
        if self.sorted_non_overlapping {
            let idx = self
                .entries
                .partition_point(|entry| entry.start_ts <= timestamp_ticks);
            let candidate = idx.checked_sub(1).and_then(|pos| self.entries.get(pos))?;
            if timestamp_ticks < candidate.end_ts {
                return candidate.params.as_ref();
            }

            return None;
        }

        for entry in &self.entries {
            if entry.start_ts <= timestamp_ticks && timestamp_ticks < entry.end_ts {
                return entry.params.as_ref();
            }
        }

        None
    }

    /// Maps table timestamps onto `frame_count` display frames assuming constant `frame_rate` (`num/den`).
    pub fn to_frame_grain_map_cfr(
        &self,
        frame_count: u64,
        frame_rate: (u64, u64),
    ) -> Result<FrameGrainMap, Av1FgsError> {
        let (fps_num, fps_den) = frame_rate;
        if fps_num == 0 || fps_den == 0 {
            return Err(Av1FgsError::InvalidTiming(format!(
                "frame rate {fps_num}/{fps_den} must have non-zero numerator and denominator"
            )));
        }

        let count_usize = usize::try_from(frame_count)
            .map_err(|_| Av1FgsError::InvalidTiming(format!("frame count {frame_count} exceeds usize")))?;
        let mut per_frame = Vec::with_capacity(count_usize);
        for frame_idx in 0..frame_count {
            let ticks = ticks_from_ratio(frame_idx, fps_den, fps_num)?;
            per_frame.push(self.lookup(ticks).cloned());
        }

        Ok(FrameGrainMap::from_vec(per_frame))
    }

    /// Maps table timestamps onto an indexed AV1 IVF stream.
    ///
    /// Uses `fps_override` (`num/den`) for 0-based CFR display-index timing when provided;
    /// otherwise maps each display frame's IVF packet PTS using the IVF header timebase.
    pub fn to_frame_grain_map_for_ivf(
        &self,
        index: &IvfIndex,
        fps_override: Option<(u64, u64)>,
    ) -> Result<FrameGrainMap, Av1FgsError> {
        if let Some(fps) = fps_override {
            return self.to_frame_grain_map_cfr(index.display_frame_count(), fps);
        }

        let header = index.ivf_header();
        if header.timebase_den == 0 || header.timebase_num == 0 {
            return Err(Av1FgsError::InvalidTiming(
                "IVF header has zero timebase; pass --fps to specify frame rate".into(),
            ));
        }

        let pts = index.display_pts();
        if pts.len() > 1 && pts.iter().all(|&timestamp| timestamp == pts[0]) {
            tracing::warn!(
                "IVF packet PTS values are constant; falling back to display-index timing from IVF header timebase (pass --fps if the header timebase does not match the stream frame rate)"
            );
            return self.to_frame_grain_map_cfr(
                index.display_frame_count(),
                (u64::from(header.timebase_den), u64::from(header.timebase_num)),
            );
        }

        if let Some(&first_pts) = pts.first()
            && first_pts != 0
        {
            tracing::warn!(
                first_pts,
                "IVF stream starts at non-zero PTS; mapping table entries against absolute PTS (pass --fps for 0-based CFR frame timing)"
            );
        }

        let timebase_num = u64::from(header.timebase_num);
        let timebase_den = u64::from(header.timebase_den);
        let mut per_frame = Vec::with_capacity(pts.len());
        for &packet_pts in pts {
            let ticks = ticks_from_ratio(packet_pts, timebase_num, timebase_den)?;
            per_frame.push(self.lookup(ticks).cloned());
        }

        Ok(FrameGrainMap::from_vec(per_frame))
    }
}

struct EntryHeader {
    start_ts: u64,
    end_ts: u64,
    apply_grain: bool,
    seed: u16,
    update_params: bool,
}

struct ParamValues {
    ar_coeff_lag: u8,
    ar_shift: u8,
    grain_scale_shift: u8,
    scaling_shift: u8,
    chroma_scaling_from_luma: bool,
    overlap_flag: bool,
    cb_mult: u8,
    cb_luma_mult: u8,
    cb_offset: u16,
    cr_mult: u8,
    cr_luma_mult: u8,
    cr_offset: u16,
}

struct PendingEntry {
    entry_line: usize,
    start_ts: u64,
    end_ts: u64,
    seed: u16,
    params: Option<ParamValues>,
    luma_points: Option<(usize, Vec<(u8, u8)>)>,
    cb_points: Option<(usize, Vec<(u8, u8)>)>,
    cr_points: Option<(usize, Vec<(u8, u8)>)>,
    luma_ar_coeffs: Option<(usize, Vec<i8>)>,
    cb_ar_coeffs: Option<(usize, Vec<i8>)>,
    cr_ar_coeffs: Option<(usize, Vec<i8>)>,
}

impl PendingEntry {
    fn new(entry_line: usize, start_ts: u64, end_ts: u64, seed: u16) -> Self {
        Self {
            entry_line,
            start_ts,
            end_ts,
            seed,
            params: None,
            luma_points: None,
            cb_points: None,
            cr_points: None,
            luma_ar_coeffs: None,
            cb_ar_coeffs: None,
            cr_ar_coeffs: None,
        }
    }
}

fn table_err(line: usize, message: impl Into<String>) -> Av1FgsError {
    Av1FgsError::InvalidGrainTable {
        line,
        message: message.into(),
    }
}

fn parse_bool_token(line: usize, token: &str, name: &str) -> Result<bool, Av1FgsError> {
    match token {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(table_err(line, format!("{name} must be 0 or 1, found '{token}'"))),
    }
}

fn parse_u8_range(line: usize, token: &str, min: u8, max: u8, name: &str) -> Result<u8, Av1FgsError> {
    let val: u8 = token
        .parse()
        .map_err(|_| table_err(line, format!("invalid {name} value '{token}'")))?;
    if !(min..=max).contains(&val) {
        return Err(table_err(
            line,
            format!("{name} value {val} out of range {min}..={max}"),
        ));
    }

    Ok(val)
}

fn parse_u16_range(line: usize, token: &str, max: u16, name: &str) -> Result<u16, Av1FgsError> {
    let val: u16 = token
        .parse()
        .map_err(|_| table_err(line, format!("invalid {name} value '{token}'")))?;
    if val > max {
        return Err(table_err(
            line,
            format!("{name} value {val} exceeds maximum {max}"),
        ));
    }

    Ok(val)
}

fn parse_entry_header<'a>(
    line: usize,
    tokens: impl Iterator<Item = &'a str>,
) -> Result<EntryHeader, Av1FgsError> {
    let parts: Vec<&str> = tokens.collect();
    if parts.len() != 5 {
        return Err(table_err(
            line,
            format!("'E' line expects 5 fields, found {}", parts.len()),
        ));
    }

    let start_ts: u64 = parts[0]
        .parse()
        .map_err(|_| table_err(line, format!("invalid start_ts '{}'", parts[0])))?;
    let end_ts: u64 = parts[1]
        .parse()
        .map_err(|_| table_err(line, format!("invalid end_ts '{}'", parts[1])))?;
    if end_ts < start_ts {
        return Err(table_err(
            line,
            format!("end_ts {end_ts} is less than start_ts {start_ts}"),
        ));
    }

    let apply_grain = parse_bool_token(line, parts[2], "apply_grain")?;
    let seed: u16 = parts[3]
        .parse()
        .map_err(|_| table_err(line, format!("invalid random_seed '{}'", parts[3])))?;
    let update_params = parse_bool_token(line, parts[4], "update_params")?;

    Ok(EntryHeader {
        start_ts,
        end_ts,
        apply_grain,
        seed,
        update_params,
    })
}

fn parse_param_line<'a>(
    line: usize,
    tokens: impl Iterator<Item = &'a str>,
) -> Result<ParamValues, Av1FgsError> {
    let parts: Vec<&str> = tokens.collect();
    if parts.len() != 12 {
        return Err(table_err(
            line,
            format!("'p' line expects 12 fields, found {}", parts.len()),
        ));
    }

    Ok(ParamValues {
        ar_coeff_lag: parse_u8_range(line, parts[0], 0, 3, "ar_coeff_lag")?,
        ar_shift: parse_u8_range(line, parts[1], 6, 9, "ar_coeff_shift")?,
        grain_scale_shift: parse_u8_range(line, parts[2], 0, 3, "grain_scale_shift")?,
        scaling_shift: parse_u8_range(line, parts[3], 8, 11, "scaling_shift")?,
        chroma_scaling_from_luma: parse_bool_token(line, parts[4], "chroma_scaling_from_luma")?,
        overlap_flag: parse_bool_token(line, parts[5], "overlap_flag")?,
        cb_mult: parse_u8_range(line, parts[6], 0, 255, "cb_mult")?,
        cb_luma_mult: parse_u8_range(line, parts[7], 0, 255, "cb_luma_mult")?,
        cb_offset: parse_u16_range(line, parts[8], 511, "cb_offset")?,
        cr_mult: parse_u8_range(line, parts[9], 0, 255, "cr_mult")?,
        cr_luma_mult: parse_u8_range(line, parts[10], 0, 255, "cr_luma_mult")?,
        cr_offset: parse_u16_range(line, parts[11], 511, "cr_offset")?,
    })
}

fn parse_scaling_line<'a>(
    line: usize,
    prefix: &str,
    max_points: usize,
    tokens: impl Iterator<Item = &'a str>,
) -> Result<Vec<(u8, u8)>, Av1FgsError> {
    let parts: Vec<&str> = tokens.collect();
    let Some(count_tok) = parts.first() else {
        return Err(table_err(line, format!("'{prefix}' line missing point count")));
    };
    let count: usize = count_tok
        .parse()
        .map_err(|_| table_err(line, format!("invalid {prefix} count '{count_tok}'")))?;
    if count > max_points {
        return Err(table_err(
            line,
            format!("{prefix} count {count} exceeds maximum {max_points}"),
        ));
    }

    let expected_tokens = 1 + 2 * count;
    if parts.len() != expected_tokens {
        return Err(table_err(
            line,
            format!(
                "'{prefix}' line expects {expected_tokens} tokens for {count} points, found {}",
                parts.len()
            ),
        ));
    }

    let mut points = Vec::with_capacity(count);
    for pair in parts[1..].as_chunks::<2>().0 {
        let knot = parse_u8_range(line, pair[0], 0, 255, "scaling knot")?;
        let scaling = parse_u8_range(line, pair[1], 0, 255, "scaling value")?;
        if let Some(&(prev_knot, _)) = points.last()
            && knot <= prev_knot
        {
            return Err(table_err(
                line,
                format!("{prefix} knot {knot} is not strictly greater than previous knot {prev_knot}"),
            ));
        }
        points.push((knot, scaling));
    }

    Ok(points)
}

fn parse_coeff_line<'a>(
    line: usize,
    prefix: &str,
    tokens: impl Iterator<Item = &'a str>,
) -> Result<Vec<i8>, Av1FgsError> {
    let mut coeffs = Vec::new();
    for token in tokens {
        let coeff: i8 = token
            .parse()
            .map_err(|_| table_err(line, format!("invalid {prefix} coefficient '{token}'")))?;
        coeffs.push(coeff);
    }

    Ok(coeffs)
}

fn apply_entry_line<'a>(
    builder: &mut PendingEntry,
    line: usize,
    prefix: &str,
    tokens: impl Iterator<Item = &'a str>,
) -> Result<(), Av1FgsError> {
    match prefix {
        "p" => {
            if builder.params.is_some() {
                return Err(table_err(line, "duplicate 'p' line in entry"));
            }
            builder.params = Some(parse_param_line(line, tokens)?);
        },
        "sY" => {
            if builder.luma_points.is_some() {
                return Err(table_err(line, "duplicate 'sY' line in entry"));
            }
            builder.luma_points = Some((line, parse_scaling_line(line, "sY", MAX_Y_POINTS, tokens)?));
        },
        "sCb" => {
            if builder.cb_points.is_some() {
                return Err(table_err(line, "duplicate 'sCb' line in entry"));
            }
            builder.cb_points = Some((line, parse_scaling_line(line, "sCb", MAX_CHROMA_POINTS, tokens)?));
        },
        "sCr" => {
            if builder.cr_points.is_some() {
                return Err(table_err(line, "duplicate 'sCr' line in entry"));
            }
            builder.cr_points = Some((line, parse_scaling_line(line, "sCr", MAX_CHROMA_POINTS, tokens)?));
        },
        "cY" => {
            if builder.luma_ar_coeffs.is_some() {
                return Err(table_err(line, "duplicate 'cY' line in entry"));
            }
            builder.luma_ar_coeffs = Some((line, parse_coeff_line(line, "cY", tokens)?));
        },
        "cCb" => {
            if builder.cb_ar_coeffs.is_some() {
                return Err(table_err(line, "duplicate 'cCb' line in entry"));
            }
            builder.cb_ar_coeffs = Some((line, parse_coeff_line(line, "cCb", tokens)?));
        },
        "cCr" => {
            if builder.cr_ar_coeffs.is_some() {
                return Err(table_err(line, "duplicate 'cCr' line in entry"));
            }
            builder.cr_ar_coeffs = Some((line, parse_coeff_line(line, "cCr", tokens)?));
        },
        _ => unreachable!("only valid prefixes reach apply_entry_line"),
    }

    Ok(())
}

fn validate_ar_coeffs(
    entry_line: usize,
    prefix: &str,
    required: bool,
    expected_len: usize,
    parsed: Option<(usize, Vec<i8>)>,
) -> Result<Vec<i8>, Av1FgsError> {
    if expected_len == 0 {
        if let Some((line, coeffs)) = parsed
            && !coeffs.is_empty()
        {
            return Err(table_err(
                line,
                format!("'{prefix}' expects 0 coefficients, found {}", coeffs.len()),
            ));
        }

        return Ok(Vec::new());
    }

    if required {
        let Some((line, coeffs)) = parsed else {
            return Err(table_err(
                entry_line,
                format!("missing required '{prefix}' line ({expected_len} coefficients)"),
            ));
        };
        if coeffs.len() != expected_len {
            return Err(table_err(
                line,
                format!(
                    "'{prefix}' expects {expected_len} coefficients, found {}",
                    coeffs.len()
                ),
            ));
        }

        return Ok(coeffs);
    }

    match parsed {
        None => Ok(Vec::new()),
        Some((_, coeffs)) if coeffs.is_empty() => Ok(Vec::new()),
        Some((_, coeffs)) if coeffs.len() == expected_len => Ok(coeffs),
        Some((line, coeffs)) => Err(table_err(
            line,
            format!(
                "'{prefix}' expects 0 or {expected_len} coefficients, found {}",
                coeffs.len()
            ),
        )),
    }
}

fn finalize_pending_entry(builder: PendingEntry) -> Result<(GrainTableEntry, FilmGrainParams), Av1FgsError> {
    let Some(param) = builder.params else {
        return Err(table_err(
            builder.entry_line,
            "entry is missing required 'p' line",
        ));
    };

    let luma_points = builder.luma_points.map_or_else(Vec::new, |(_, pts)| pts);
    let (cb_line, mut cb_points) = builder.cb_points.unwrap_or((builder.entry_line, Vec::new()));
    let (cr_line, mut cr_points) = builder.cr_points.unwrap_or((builder.entry_line, Vec::new()));

    if param.chroma_scaling_from_luma {
        if !cb_points.is_empty() {
            return Err(table_err(
                cb_line,
                "'sCb' must be empty or omitted when chroma_scaling_from_luma=1",
            ));
        }

        if !cr_points.is_empty() {
            return Err(table_err(
                cr_line,
                "'sCr' must be empty or omitted when chroma_scaling_from_luma=1",
            ));
        }
    }

    let pos_luma = num_pos_luma(param.ar_coeff_lag);
    let pos_chroma = pos_luma + usize::from(!luma_points.is_empty());

    let luma_ar_coeffs = validate_ar_coeffs(
        builder.entry_line,
        "cY",
        !luma_points.is_empty(),
        pos_luma,
        builder.luma_ar_coeffs,
    )?;
    let mut cb_ar_coeffs = validate_ar_coeffs(
        builder.entry_line,
        "cCb",
        param.chroma_scaling_from_luma || !cb_points.is_empty(),
        pos_chroma,
        builder.cb_ar_coeffs,
    )?;
    let mut cr_ar_coeffs = validate_ar_coeffs(
        builder.entry_line,
        "cCr",
        param.chroma_scaling_from_luma || !cr_points.is_empty(),
        pos_chroma,
        builder.cr_ar_coeffs,
    )?;

    let chroma = if param.chroma_scaling_from_luma {
        Some(ChromaGrainParams {
            chroma_scaling_from_luma: true,
            cb_points: Vec::new(),
            cr_points: Vec::new(),
            cb_ar_coeffs,
            cr_ar_coeffs,
            cb_mult: param.cb_mult,
            cb_luma_mult: param.cb_luma_mult,
            cb_offset: param.cb_offset,
            cr_mult: param.cr_mult,
            cr_luma_mult: param.cr_luma_mult,
            cr_offset: param.cr_offset,
        })
    } else {
        let cb_active = cb_points.iter().any(|&(_, scaling)| scaling != 0);
        let cr_active = cr_points.iter().any(|&(_, scaling)| scaling != 0);
        if !cb_active && !cr_active {
            None
        } else {
            let (cb_mult, cb_luma_mult, cb_offset) = if cb_active {
                (param.cb_mult, param.cb_luma_mult, param.cb_offset)
            } else {
                cb_points.clear();
                cb_ar_coeffs.clear();
                (
                    ChromaGrainParams::DEFAULT_MULT,
                    ChromaGrainParams::DEFAULT_LUMA_MULT,
                    ChromaGrainParams::DEFAULT_OFFSET,
                )
            };

            let (cr_mult, cr_luma_mult, cr_offset) = if cr_active {
                (param.cr_mult, param.cr_luma_mult, param.cr_offset)
            } else {
                cr_points.clear();
                cr_ar_coeffs.clear();
                (
                    ChromaGrainParams::DEFAULT_MULT,
                    ChromaGrainParams::DEFAULT_LUMA_MULT,
                    ChromaGrainParams::DEFAULT_OFFSET,
                )
            };

            Some(ChromaGrainParams {
                chroma_scaling_from_luma: false,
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
        }
    };

    let resolved = FilmGrainParams {
        seed: builder.seed,
        ar_coeff_lag: param.ar_coeff_lag,
        ar_shift: param.ar_shift,
        scaling_shift: param.scaling_shift,
        grain_scale_shift: param.grain_scale_shift,
        overlap_flag: param.overlap_flag,
        luma_points,
        luma_ar_coeffs,
        chroma,
    };

    let entry = GrainTableEntry {
        start_ts: builder.start_ts,
        end_ts: builder.end_ts,
        params: Some(resolved.clone()),
    };

    Ok((entry, resolved))
}

fn ticks_from_ratio(count: u64, num: u64, den: u64) -> Result<u64, Av1FgsError> {
    if den == 0 {
        return Err(Av1FgsError::InvalidTiming(
            "timing denominator must be non-zero".into(),
        ));
    }

    let num_128 = u128::from(count)
        .checked_mul(u128::from(num))
        .and_then(|val| val.checked_mul(u128::from(GRAIN_TABLE_TICKS_PER_SECOND)))
        .and_then(|val| val.checked_add(u128::from(den) / 2))
        .ok_or_else(|| {
            Av1FgsError::InvalidTiming(format!(
                "timestamp conversion overflow for count={count}, ratio={num}/{den}"
            ))
        })?;

    let ticks = num_128 / u128::from(den);
    u64::try_from(ticks).map_err(|_| {
        Av1FgsError::InvalidTiming(format!(
            "timestamp {ticks} exceeds u64::MAX for count={count}, ratio={num}/{den}"
        ))
    })
}
