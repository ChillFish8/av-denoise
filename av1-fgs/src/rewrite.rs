use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, Write};
use std::ops::RangeInclusive;
use std::path::Path;

use crate::bitstream::BitReader;
use crate::error::Av1FgsError;
use crate::frame_header::{ParsedFrameHeader, parse_uncompressed_header, rewrite_frame_obu_payload};
use crate::frame_refs::{FrameLocation, FrameType, RefSlots};
use crate::grain_params::{FilmGrainParams, ParsedFullGrain, parse_film_grain_params_full};
use crate::ivf::{IvfHeader, IvfReader, IvfWriter};
use crate::obu::{ObuSlice, ObuType, parse_tu_obus, write_obu};
use crate::seq_header::{SequenceHeader, SequenceInfo};

/// Per-display-frame film grain parameter table indexed by display order (`0..frame_count`).
#[derive(Debug, Clone, Default)]
pub struct FrameGrainMap {
    entries: Vec<Option<FilmGrainParams>>,
}

impl FrameGrainMap {
    /// Creates an all-`None` (grain-free) map of length `len`.
    pub fn new(len: usize) -> Self {
        Self {
            entries: vec![None; len],
        }
    }

    /// Creates a map from an explicit vector of per-display-frame parameters.
    pub fn from_vec(entries: Vec<Option<FilmGrainParams>>) -> Self {
        Self { entries }
    }

    /// Returns the film grain parameters assigned to `display_idx`, if any.
    pub fn get(&self, display_idx: u64) -> Option<&FilmGrainParams> {
        usize::try_from(display_idx)
            .ok()
            .and_then(|idx| self.entries.get(idx))
            .and_then(Option::as_ref)
    }

    /// Returns the number of display frames covered by this map.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the map has zero frames.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// A proven closed-GOP random-access segment within an AV1 IVF stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClosedGop {
    /// First Temporal Unit index (inclusive) in the input IVF.
    pub start_tu: usize,
    /// Last Temporal Unit index (exclusive) in the input IVF.
    pub end_tu_exclusive: usize,
    /// Byte offset of the 12-byte IVF packet header for `start_tu` (`>= 32`).
    pub start_byte_offset: u64,
    /// First display-order frame produced by this GOP (inclusive).
    pub first_display_frame: u64,
    /// Last display-order frame produced by this GOP (inclusive).
    pub last_display_frame: u64,
    /// Parsed `SequenceHeader` active at `start_tu` (for seek-based slicing).
    seq_header: SequenceHeader,
    /// Original unpatched `OBU_SEQUENCE_HEADER` bytes active at `start_tu`.
    raw_seq_obu: Vec<u8>,
    /// Patched `OBU_SEQUENCE_HEADER` bytes active at `start_tu` (for injection if omitted).
    patched_seq_obu: Vec<u8>,
    /// Whether at least one display frame was emitted inside this GOP.
    has_frames: bool,
}

/// Header-only scan index of an AV1 IVF stream produced by [scan_ivf].
#[derive(Debug, Clone)]
pub struct IvfIndex {
    ivf_header: IvfHeader,
    sequence: SequenceInfo,
    display_frame_count: u64,
    display_pts: Vec<u64>,
    display_width: u32,
    display_height: u32,
    reused_show_existing: u64,
    closed_gops: Vec<ClosedGop>,
    frame_display_map: HashMap<FrameLocation, Option<u64>>,
}

impl IvfIndex {
    /// Returns the parsed 32-byte IVF container header.
    pub fn ivf_header(&self) -> &IvfHeader {
        &self.ivf_header
    }

    /// Returns the stream's active [SequenceInfo].
    pub fn sequence(&self) -> &SequenceInfo {
        &self.sequence
    }

    /// Returns the exact count of displayed frames (including `show_existing_frame`).
    pub fn display_frame_count(&self) -> u64 {
        self.display_frame_count
    }

    /// Returns the IVF packet PTS for each display frame in presentation order (`0..display_frame_count`).
    pub fn display_pts(&self) -> &[u64] {
        &self.display_pts
    }

    /// Returns the first displayed frame's upscaled width in pixels.
    pub fn display_width(&self) -> u32 {
        self.display_width
    }

    /// Returns the first displayed frame's height in pixels.
    pub fn display_height(&self) -> u32 {
        self.display_height
    }

    /// Returns how many `show_existing_frame` headers reused an already-displayed altref.
    pub fn reused_show_existing(&self) -> u64 {
        self.reused_show_existing
    }

    /// Returns the closed-GOP random-access table discovered during scanning.
    pub fn closed_gops(&self) -> &[ClosedGop] {
        &self.closed_gops
    }

    /// Returns the total display frames covered by all closed GOPs overlapping `windows`.
    pub fn selected_gop_frames(&self, windows: &[RangeInclusive<u64>]) -> u64 {
        let mut total = 0u64;
        for gop in &self.closed_gops {
            let overlaps = windows
                .iter()
                .any(|w| *w.start() <= gop.last_display_frame && *w.end() >= gop.first_display_frame);
            if overlaps {
                total += gop.last_display_frame - gop.first_display_frame + 1;
            }
        }

        total
    }
}

/// Translation table mapping original display frame windows to a sliced temporary IVF.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlicedFrameMap {
    /// One inclusive display-frame range in the sliced IVF per requested input window.
    pub window_ranges: Vec<RangeInclusive<u64>>,
    /// Total display frames present in the sliced IVF.
    pub total_frames: u64,
}

/// Performs a fast header-only scan of an AV1 `.ivf` file, building an [IvfIndex].
pub fn scan_ivf(path: &Path) -> Result<IvfIndex, Av1FgsError> {
    let file = File::open(path)?;
    scan_ivf_reader(file)
}

/// Accumulates state while scanning Temporal Units in [scan_ivf_reader].
#[derive(Default)]
struct ScanState {
    active_seq: Option<SequenceHeader>,
    active_raw_seq_obu: Option<Vec<u8>>,
    active_patched_seq_obu: Option<Vec<u8>>,
    refs: RefSlots,
    display_idx: u64,
    display_pts: Vec<u64>,
    display_width: u32,
    display_height: u32,
    reused_show_existing: u64,
    frame_display_map: HashMap<FrameLocation, Option<u64>>,
    closed_gops: Vec<ClosedGop>,
}

impl ScanState {
    fn new() -> Self {
        Self {
            refs: RefSlots::new(),
            ..Self::default()
        }
    }

    fn handle_sequence_header(&mut self, obu: &ObuSlice<'_>) -> Result<(), Av1FgsError> {
        let seq = SequenceHeader::parse(obu.payload)?;
        if let Some(prev) = &self.active_seq {
            prev.check_compatible(&seq)?;
        }

        let patched_payload = seq.patch_film_grain_present(obu.payload);
        let mut patched_obu = Vec::with_capacity(obu.raw.len() + 4);
        write_obu(obu.header, &patched_payload, &mut patched_obu);
        self.active_raw_seq_obu = Some(obu.raw.to_vec());
        self.active_patched_seq_obu = Some(patched_obu);
        self.active_seq = Some(seq);
        Ok(())
    }

    fn handle_frame_obu(
        &mut self,
        obu: &ObuSlice<'_>,
        tu_idx: usize,
        pkt_offset: u64,
        obu_idx: usize,
        pts: u64,
        first_coded_frame_in_tu: &mut bool,
    ) -> Result<(), Av1FgsError> {
        let seq = self.active_seq.as_ref().ok_or_else(|| {
            Av1FgsError::InvalidBitstream("frame header encountered before sequence header".into())
        })?;
        let loc = FrameLocation { tu_idx, obu_idx };
        let parsed = parse_uncompressed_header(
            obu.payload,
            seq,
            &self.refs,
            obu.header.temporal_id,
            obu.header.spatial_id,
            loc,
        )?;

        if *first_coded_frame_in_tu {
            *first_coded_frame_in_tu = false;
            self.maybe_start_closed_gop(&parsed, tu_idx, pkt_offset);
        }

        if parsed.show_existing_frame {
            self.record_show_existing(&parsed, pts)
        } else {
            self.record_coded_frame(&parsed, loc, pts);
            Ok(())
        }
    }

    fn maybe_start_closed_gop(&mut self, parsed: &ParsedFrameHeader, tu_idx: usize, pkt_offset: u64) {
        if parsed.show_existing_frame || parsed.frame_type != FrameType::Key || !parsed.show_frame {
            return;
        }
        let (Some(seq), Some(raw_seq), Some(patched_seq)) = (
            &self.active_seq,
            &self.active_raw_seq_obu,
            &self.active_patched_seq_obu,
        ) else {
            return;
        };

        if let Some(prev_gop) = self.closed_gops.last_mut() {
            prev_gop.end_tu_exclusive = tu_idx;
        }

        self.closed_gops.push(ClosedGop {
            start_tu: tu_idx,
            end_tu_exclusive: tu_idx,
            start_byte_offset: pkt_offset,
            first_display_frame: self.display_idx,
            last_display_frame: self.display_idx,
            seq_header: seq.clone(),
            raw_seq_obu: raw_seq.clone(),
            patched_seq_obu: patched_seq.clone(),
            has_frames: false,
        });
    }

    fn record_show_existing(&mut self, parsed: &ParsedFrameHeader, pts: u64) -> Result<(), Av1FgsError> {
        let map_idx = parsed
            .frame_to_show_map_idx
            .ok_or_else(|| Av1FgsError::InvalidBitstream("missing frame_to_show_map_idx".into()))?;
        let target_slot = *self.refs.slot(map_idx);

        if let Some(target_loc) = target_slot.owner {
            match self.frame_display_map.get(&target_loc).copied().flatten() {
                Some(_) => {
                    self.reused_show_existing += 1;
                },
                None => {
                    self.frame_display_map.insert(target_loc, Some(self.display_idx));
                },
            }
        }

        if self.display_width == 0 {
            self.display_width = parsed.upscaled_width;
            self.display_height = parsed.frame_height;
        }

        if parsed.frame_type == FrameType::Key {
            self.refs.refresh_all_from(map_idx);
        }

        record_display_frame_in_gop(
            &mut self.closed_gops,
            self.display_idx,
            self.active_seq.as_ref(),
            self.active_raw_seq_obu.as_deref(),
            self.active_patched_seq_obu.as_deref(),
        );
        self.display_pts.push(pts);
        self.display_idx += 1;
        Ok(())
    }

    fn record_coded_frame(&mut self, parsed: &ParsedFrameHeader, loc: FrameLocation, pts: u64) {
        self.frame_display_map.entry(loc).or_insert(None);

        if parsed.show_frame {
            if self.display_width == 0 {
                self.display_width = parsed.upscaled_width;
                self.display_height = parsed.frame_height;
            }
            self.frame_display_map.insert(loc, Some(self.display_idx));
            record_display_frame_in_gop(
                &mut self.closed_gops,
                self.display_idx,
                self.active_seq.as_ref(),
                self.active_raw_seq_obu.as_deref(),
                self.active_patched_seq_obu.as_deref(),
            );
            self.display_pts.push(pts);
            self.display_idx += 1;
        }

        if let Some(slot_state) = &parsed.next_slot_state {
            self.refs.refresh(parsed.refresh_frame_flags, slot_state);
        }
    }

    fn into_index(mut self, ivf_header: IvfHeader, total_tus: usize) -> Result<IvfIndex, Av1FgsError> {
        let seq = self
            .active_seq
            .ok_or_else(|| Av1FgsError::InvalidBitstream("no sequence header found in ivf stream".into()))?;

        if let Some(last_gop) = self.closed_gops.last_mut() {
            last_gop.end_tu_exclusive = total_tus;
        } else if total_tus > 0 && self.display_idx > 0 {
            self.closed_gops.push(ClosedGop {
                start_tu: 0,
                end_tu_exclusive: total_tus,
                start_byte_offset: 32,
                first_display_frame: 0,
                last_display_frame: self.display_idx - 1,
                seq_header: seq.clone(),
                raw_seq_obu: self.active_raw_seq_obu.unwrap_or_default(),
                patched_seq_obu: self.active_patched_seq_obu.unwrap_or_default(),
                has_frames: true,
            });
        }

        self.closed_gops.retain(|gop| gop.has_frames);

        if self.display_width == 0 {
            self.display_width = seq.max_frame_width_minus_1 + 1;
            self.display_height = seq.max_frame_height_minus_1 + 1;
        }

        tracing::debug!(
            display_frames = self.display_idx,
            display_width = self.display_width,
            display_height = self.display_height,
            closed_gops = self.closed_gops.len(),
            reused_show_existing = self.reused_show_existing,
            "scanned av1 ivf stream"
        );

        debug_assert_eq!(self.display_pts.len() as u64, self.display_idx);

        Ok(IvfIndex {
            ivf_header,
            sequence: seq.info(),
            display_frame_count: self.display_idx,
            display_pts: self.display_pts,
            display_width: self.display_width,
            display_height: self.display_height,
            reused_show_existing: self.reused_show_existing,
            closed_gops: self.closed_gops,
            frame_display_map: self.frame_display_map,
        })
    }
}

/// Scans an AV1 IVF stream from any [Read] source.
pub(crate) fn scan_ivf_reader<R: Read>(reader: R) -> Result<IvfIndex, Av1FgsError> {
    let mut ivf = IvfReader::new(reader)?;
    let ivf_header = *ivf.header();
    let mut state = ScanState::new();
    let mut tu_idx = 0usize;
    let mut pkt_buf = Vec::new();

    while let Some((pkt_offset, pts)) = ivf.next_packet_into(&mut pkt_buf)? {
        let obus = parse_tu_obus(&pkt_buf)?;
        let mut first_coded_frame_in_tu = true;

        for (obu_idx, obu) in obus.iter().enumerate() {
            match obu.header.obu_type {
                ObuType::SequenceHeader => state.handle_sequence_header(obu)?,
                ObuType::FrameHeader | ObuType::Frame => {
                    state.handle_frame_obu(
                        obu,
                        tu_idx,
                        pkt_offset,
                        obu_idx,
                        pts,
                        &mut first_coded_frame_in_tu,
                    )?;
                },
                ObuType::RedundantFrameHeader => {
                    // Per AV1 §5.3.1, redundant frame headers repeat the preceding frame header
                    // and never advance display order or mutate RefSlots.
                },
                _ => {},
            }
        }
        tu_idx += 1;
    }

    state.into_index(ivf_header, tu_idx)
}

/// Reads the effective AV1 [FilmGrainParams] for every displayed frame in presentation order.
///
/// Resolves `update_grain = 0` reference-slot inheritance and `show_existing_frame` altref display.
/// Returns `None` for frames where `apply_grain == 0` or `film_grain_params_present == 0`.
pub fn read_ivf_grain_params(path: &Path) -> Result<Vec<Option<FilmGrainParams>>, Av1FgsError> {
    let file = File::open(path)?;
    read_ivf_grain_params_reader(file)
}

/// Reader-generic implementation of [read_ivf_grain_params].
pub(crate) fn read_ivf_grain_params_reader<R: Read>(
    reader: R,
) -> Result<Vec<Option<FilmGrainParams>>, Av1FgsError> {
    let mut ivf = IvfReader::new(reader)?;
    let mut active_seq: Option<SequenceHeader> = None;
    let mut refs = RefSlots::new();
    let mut ref_grain: [Option<FilmGrainParams>; 8] = std::array::from_fn(|_| None);
    let mut out = Vec::new();
    let mut tu_idx = 0usize;
    let mut pkt_buf = Vec::new();

    while ivf.next_packet_into(&mut pkt_buf)?.is_some() {
        let obus = parse_tu_obus(&pkt_buf)?;
        for (obu_idx, obu) in obus.iter().enumerate() {
            match obu.header.obu_type {
                ObuType::SequenceHeader => {
                    let seq = SequenceHeader::parse(obu.payload)?;
                    if let Some(prev) = &active_seq {
                        prev.check_compatible(&seq)?;
                    }
                    active_seq = Some(seq);
                },
                ObuType::FrameHeader | ObuType::Frame => {
                    let seq = active_seq.as_ref().ok_or_else(|| {
                        Av1FgsError::InvalidBitstream(
                            "frame header encountered before sequence header".into(),
                        )
                    })?;
                    let loc = FrameLocation { tu_idx, obu_idx };
                    let parsed = parse_uncompressed_header(
                        obu.payload,
                        seq,
                        &refs,
                        obu.header.temporal_id,
                        obu.header.spatial_id,
                        loc,
                    )?;

                    if parsed.show_existing_frame {
                        let map_idx = parsed.frame_to_show_map_idx.ok_or_else(|| {
                            Av1FgsError::InvalidBitstream("missing frame_to_show_map_idx".into())
                        })?;
                        let slot_grain = ref_grain[map_idx].clone();
                        out.push(slot_grain.clone());

                        if parsed.frame_type == FrameType::Key {
                            refs.refresh_all_from(map_idx);
                            for slot in &mut ref_grain {
                                *slot = slot_grain.clone();
                            }
                        }
                    } else {
                        let frame_grain = if seq.film_grain_params_present && parsed.has_film_grain_slot {
                            let mut br = BitReader::new_at(obu.payload, parsed.fg_start_bit);
                            match parse_film_grain_params_full(
                                &mut br,
                                seq,
                                parsed.frame_type == FrameType::Inter,
                            )? {
                                ParsedFullGrain::None => None,
                                ParsedFullGrain::Ref { seed, ref_idx } => {
                                    ref_grain[ref_idx].clone().map(|mut inherited| {
                                        inherited.seed = seed;
                                        inherited
                                    })
                                },
                                ParsedFullGrain::Full(params) => Some(params),
                            }
                        } else {
                            None
                        };

                        if parsed.show_frame {
                            out.push(frame_grain.clone());
                        }

                        if let Some(slot_state) = &parsed.next_slot_state {
                            refs.refresh(parsed.refresh_frame_flags, slot_state);
                            for (slot_idx, slot) in ref_grain.iter_mut().enumerate() {
                                if (parsed.refresh_frame_flags & (1u8 << slot_idx)) != 0 {
                                    *slot = frame_grain.clone();
                                }
                            }
                        }
                    }
                },
                ObuType::RedundantFrameHeader => {},
                _ => {},
            }
        }
        tu_idx += 1;
    }

    Ok(out)
}

/// Streams `input`, strips any pre-existing FGS, and writes a new AV1 IVF with `grain` applied.
///
/// Returns `(output, written_packet_count)`.
pub fn rewrite_ivf<W: Write + Seek>(
    input: &Path,
    output: W,
    index: &IvfIndex,
    grain: &FrameGrainMap,
) -> Result<(W, u64), Av1FgsError> {
    let reader = File::open(input)?;
    rewrite_ivf_io(reader, output, index, grain)
}

/// Streaming implementation of [rewrite_ivf] over generic [Read], [Write], and [Seek].
pub(crate) fn rewrite_ivf_io<R: Read, W: Write + Seek>(
    input: R,
    output: W,
    index: &IvfIndex,
    grain: &FrameGrainMap,
) -> Result<(W, u64), Av1FgsError> {
    let mut reader = IvfReader::new(input)?;
    let mut writer = IvfWriter::new(output, index.ivf_header)?;

    let mut active_seq: Option<SequenceHeader> = None;
    let mut refs = RefSlots::new();
    let mut tu_idx = 0usize;
    let mut pkt_buf = Vec::new();
    let mut out_tu = Vec::new();

    while let Some((_, pts)) = reader.next_packet_into(&mut pkt_buf)? {
        let obus = parse_tu_obus(&pkt_buf)?;
        out_tu.clear();
        rewrite_tu_obus(
            &obus,
            tu_idx,
            None,
            &mut active_seq,
            &mut refs,
            index,
            grain,
            &mut out_tu,
        )?;
        writer.write_packet(pts, &out_tu)?;
        tu_idx += 1;
    }

    let (raw, written) = writer.finish()?;
    Ok((raw, u64::from(written)))
}

/// Extracts the minimal closed-GOP spans covering `windows`, injects `grain`, and writes a
/// standalone temporary AV1 IVF with monotonic packet PTS (`0, 1, 2, ...`).
pub fn slice_and_rewrite_ivf<W: Write + Seek>(
    input: &Path,
    output: W,
    index: &IvfIndex,
    windows: &[RangeInclusive<u64>],
    grain: &FrameGrainMap,
) -> Result<(W, SlicedFrameMap), Av1FgsError> {
    let reader = File::open(input)?;
    slice_and_rewrite_ivf_io(reader, output, index, windows, grain)
}

/// Streaming implementation of [slice_and_rewrite_ivf] over generic [Read], [Seek], and [Write].
pub(crate) fn slice_and_rewrite_ivf_io<R: Read + Seek, W: Write + Seek>(
    input: R,
    output: W,
    index: &IvfIndex,
    windows: &[RangeInclusive<u64>],
    grain: &FrameGrainMap,
) -> Result<(W, SlicedFrameMap), Av1FgsError> {
    let out_header = sliced_ivf_header(index);

    if windows.is_empty() {
        let writer = IvfWriter::new(output, out_header)?;
        let (raw, _) = writer.finish()?;
        return Ok((
            raw,
            SlicedFrameMap {
                window_ranges: Vec::new(),
                total_frames: 0,
            },
        ));
    }

    let (spans, window_ranges, total_frames) = select_gop_spans(index, windows)?;
    let mut reader = IvfReader::new(input)?;
    let mut writer = IvfWriter::new(output, out_header)?;

    let mut sliced_pts = 0u64;
    let mut pkt_buf = Vec::new();
    let mut out_tu = Vec::new();

    for span in &spans {
        reader.seek_to_packet(span.start_byte_offset)?;
        let mut active_seq = Some(span.seq_header.clone());
        let mut refs = RefSlots::new();

        for tu_idx in span.start_tu..span.end_tu_exclusive {
            if reader.next_packet_into(&mut pkt_buf)?.is_none() {
                return Err(Av1FgsError::UnexpectedEof);
            }

            let obus = parse_tu_obus(&pkt_buf)?;
            let inject_seq = resolve_span_seq_injection(tu_idx, span, &obus, &mut refs);

            out_tu.clear();
            rewrite_tu_obus(
                &obus,
                tu_idx,
                inject_seq,
                &mut active_seq,
                &mut refs,
                index,
                grain,
                &mut out_tu,
            )?;
            writer.write_packet(sliced_pts, &out_tu)?;
            sliced_pts += 1;
        }
    }

    let (raw, _) = writer.finish()?;
    Ok((
        raw,
        SlicedFrameMap {
            window_ranges,
            total_frames,
        },
    ))
}

/// Extracts the minimal closed-GOP spans covering `windows` verbatim without rewriting OBUs,
/// injecting the active unpatched `OBU_SEQUENCE_HEADER` at span starts only when omitted.
pub fn slice_ivf_raw<W: Write + Seek>(
    input: &Path,
    output: W,
    index: &IvfIndex,
    windows: &[RangeInclusive<u64>],
) -> Result<(W, SlicedFrameMap), Av1FgsError> {
    let reader = File::open(input)?;
    slice_ivf_raw_io(reader, output, index, windows)
}

/// Streaming implementation of [slice_ivf_raw] over generic [Read], [Seek], and [Write].
pub(crate) fn slice_ivf_raw_io<R: Read + Seek, W: Write + Seek>(
    input: R,
    output: W,
    index: &IvfIndex,
    windows: &[RangeInclusive<u64>],
) -> Result<(W, SlicedFrameMap), Av1FgsError> {
    let out_header = sliced_ivf_header(index);

    if windows.is_empty() {
        let writer = IvfWriter::new(output, out_header)?;
        let (raw, _) = writer.finish()?;
        return Ok((
            raw,
            SlicedFrameMap {
                window_ranges: Vec::new(),
                total_frames: 0,
            },
        ));
    }

    let (spans, window_ranges, total_frames) = select_gop_spans(index, windows)?;
    let mut reader = IvfReader::new(input)?;
    let mut writer = IvfWriter::new(output, out_header)?;

    let mut sliced_pts = 0u64;
    let mut pkt_buf = Vec::new();
    let mut out_tu = Vec::new();

    for span in &spans {
        reader.seek_to_packet(span.start_byte_offset)?;

        for tu_idx in span.start_tu..span.end_tu_exclusive {
            if reader.next_packet_into(&mut pkt_buf)?.is_none() {
                return Err(Av1FgsError::UnexpectedEof);
            }

            if tu_idx == span.start_tu && !span.raw_seq_obu.is_empty() {
                let obus = parse_tu_obus(&pkt_buf)?;
                let has_seq = obus
                    .iter()
                    .any(|obu| obu.header.obu_type == ObuType::SequenceHeader);
                if !has_seq {
                    out_tu.clear();
                    inject_raw_seq_header(&obus, &pkt_buf, span.raw_seq_obu, &mut out_tu);
                    writer.write_packet(sliced_pts, &out_tu)?;
                    sliced_pts += 1;
                    continue;
                }
            }

            writer.write_packet(sliced_pts, &pkt_buf)?;
            sliced_pts += 1;
        }
    }

    let (raw, _) = writer.finish()?;
    Ok((
        raw,
        SlicedFrameMap {
            window_ranges,
            total_frames,
        },
    ))
}

fn sliced_ivf_header(index: &IvfIndex) -> IvfHeader {
    let mut out_header = index.ivf_header;
    if out_header.timebase_den == 0 || out_header.timebase_num == 0 {
        out_header.timebase_den = 24;
        out_header.timebase_num = 1;
    }
    out_header.frame_count = 0;
    out_header
}

fn inject_raw_seq_header(obus: &[ObuSlice<'_>], pkt_buf: &[u8], raw_seq_obu: &[u8], out_tu: &mut Vec<u8>) {
    if let Some(first) = obus.first()
        && first.header.obu_type == ObuType::TemporalDelimiter
    {
        let td_len = first.raw.len();
        out_tu.extend_from_slice(&pkt_buf[..td_len]);
        out_tu.extend_from_slice(raw_seq_obu);
        out_tu.extend_from_slice(&pkt_buf[td_len..]);
    } else {
        out_tu.extend_from_slice(raw_seq_obu);
        out_tu.extend_from_slice(pkt_buf);
    }
}

type SelectedGopSpans<'a> = (Vec<GopSpan<'a>>, Vec<RangeInclusive<u64>>, u64);

fn select_gop_spans<'a>(
    index: &'a IvfIndex,
    windows: &[RangeInclusive<u64>],
) -> Result<SelectedGopSpans<'a>, Av1FgsError> {
    for w in windows {
        if *w.start() > *w.end() || *w.end() >= index.display_frame_count {
            return Err(Av1FgsError::InvalidBitstream(format!(
                "requested window {}..={} is out of bounds for {} display frames",
                w.start(),
                w.end(),
                index.display_frame_count
            )));
        }
    }

    let mut selected = vec![false; index.closed_gops.len()];
    for (g_idx, gop) in index.closed_gops.iter().enumerate() {
        for w in windows {
            if *w.start() <= gop.last_display_frame && *w.end() >= gop.first_display_frame {
                selected[g_idx] = true;
                break;
            }
        }
    }

    let mut gop_sliced_start: Vec<Option<u64>> = vec![None; index.closed_gops.len()];
    let mut total_frames = 0u64;
    let mut spans: Vec<GopSpan<'_>> = Vec::new();

    for (g_idx, gop) in index.closed_gops.iter().enumerate() {
        if !selected[g_idx] {
            continue;
        }
        gop_sliced_start[g_idx] = Some(total_frames);
        let gop_frames = gop.last_display_frame - gop.first_display_frame + 1;
        total_frames += gop_frames;

        if let Some(last_span) = spans.last_mut()
            && last_span.end_tu_exclusive == gop.start_tu
        {
            last_span.end_tu_exclusive = gop.end_tu_exclusive;
        } else {
            spans.push(GopSpan {
                start_tu: gop.start_tu,
                end_tu_exclusive: gop.end_tu_exclusive,
                start_byte_offset: gop.start_byte_offset,
                seq_header: &gop.seq_header,
                patched_seq_obu: &gop.patched_seq_obu,
                raw_seq_obu: &gop.raw_seq_obu,
            });
        }
    }

    let mut window_ranges = Vec::with_capacity(windows.len());
    for w in windows {
        let sliced_start = translate_frame(*w.start(), &index.closed_gops, &gop_sliced_start)?;
        let sliced_end = translate_frame(*w.end(), &index.closed_gops, &gop_sliced_start)?;
        window_ranges.push(sliced_start..=sliced_end);
    }

    Ok((spans, window_ranges, total_frames))
}

struct GopSpan<'a> {
    start_tu: usize,
    end_tu_exclusive: usize,
    start_byte_offset: u64,
    seq_header: &'a SequenceHeader,
    patched_seq_obu: &'a [u8],
    raw_seq_obu: &'a [u8],
}

fn translate_frame(
    orig_frame: u64,
    gops: &[ClosedGop],
    gop_sliced_start: &[Option<u64>],
) -> Result<u64, Av1FgsError> {
    for (g_idx, gop) in gops.iter().enumerate() {
        if orig_frame >= gop.first_display_frame && orig_frame <= gop.last_display_frame {
            let base = gop_sliced_start[g_idx].ok_or_else(|| {
                Av1FgsError::InvalidBitstream(format!(
                    "gop {g_idx} covering frame {orig_frame} was not selected"
                ))
            })?;
            return Ok(base + (orig_frame - gop.first_display_frame));
        }
    }

    Err(Av1FgsError::InvalidBitstream(format!(
        "frame {orig_frame} not covered by any closed gop"
    )))
}

fn record_display_frame_in_gop(
    gops: &mut Vec<ClosedGop>,
    display_idx: u64,
    active_seq: Option<&SequenceHeader>,
    active_raw_seq_obu: Option<&[u8]>,
    active_patched_seq_obu: Option<&[u8]>,
) {
    if gops.is_empty() {
        let Some(seq) = active_seq else {
            return;
        };
        gops.push(ClosedGop {
            start_tu: 0,
            end_tu_exclusive: 0,
            start_byte_offset: 32,
            first_display_frame: display_idx,
            last_display_frame: display_idx,
            seq_header: seq.clone(),
            raw_seq_obu: active_raw_seq_obu.map(ToOwned::to_owned).unwrap_or_default(),
            patched_seq_obu: active_patched_seq_obu.map(ToOwned::to_owned).unwrap_or_default(),
            has_frames: true,
        });
        return;
    }

    if let Some(gop) = gops.last_mut() {
        if !gop.has_frames {
            gop.first_display_frame = display_idx;
            gop.has_frames = true;
        }
        gop.last_display_frame = display_idx;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared TU rewriter avoids duplicating OBU state-machine logic between full and sliced rewrites"
)]
fn rewrite_tu_obus(
    obus: &[ObuSlice<'_>],
    tu_idx: usize,
    inject_seq_obu: Option<&[u8]>,
    active_seq: &mut Option<SequenceHeader>,
    refs: &mut RefSlots,
    index: &IvfIndex,
    grain: &FrameGrainMap,
    out_tu: &mut Vec<u8>,
) -> Result<(), Av1FgsError> {
    // Per AV1 §7.5, an injected Sequence Header must appear immediately after any leading
    // OBU_TEMPORAL_DELIMITER (or at byte 0 if none is present).
    let mut seq_pending = inject_seq_obu;
    if let Some(seq_bytes) = seq_pending
        && !obus
            .first()
            .is_some_and(|obu| obu.header.obu_type == ObuType::TemporalDelimiter)
    {
        out_tu.extend_from_slice(seq_bytes);
        seq_pending = None;
    }

    let mut last_rewritten_frame_header: Option<Vec<u8>> = None;

    for (obu_idx, obu) in obus.iter().enumerate() {
        match obu.header.obu_type {
            ObuType::TemporalDelimiter => {
                out_tu.extend_from_slice(obu.raw);
                if let Some(seq_bytes) = seq_pending.take() {
                    out_tu.extend_from_slice(seq_bytes);
                }
            },
            ObuType::SequenceHeader => {
                let seq = SequenceHeader::parse(obu.payload)?;
                let patched = seq.patch_film_grain_present(obu.payload);
                write_obu(obu.header, &patched, out_tu);
                *active_seq = Some(seq);
                seq_pending = None;
            },
            ObuType::FrameHeader | ObuType::Frame => {
                let seq = active_seq.as_ref().ok_or_else(|| {
                    Av1FgsError::InvalidBitstream("frame header encountered before sequence header".into())
                })?;
                let loc = FrameLocation { tu_idx, obu_idx };
                let parsed = parse_uncompressed_header(
                    obu.payload,
                    seq,
                    refs,
                    obu.header.temporal_id,
                    obu.header.spatial_id,
                    loc,
                )?;
                let display_idx = index.frame_display_map.get(&loc).copied().flatten();
                let params = display_idx.and_then(|idx| grain.get(idx));
                let rewritten_payload =
                    rewrite_frame_obu_payload(obu.header.obu_type, obu.payload, &parsed, seq, params);
                write_obu(obu.header, &rewritten_payload, out_tu);

                if obu.header.obu_type == ObuType::FrameHeader {
                    last_rewritten_frame_header = Some(rewritten_payload);
                } else {
                    last_rewritten_frame_header = None;
                }

                if parsed.show_existing_frame {
                    if let Some(map_idx) = parsed.frame_to_show_map_idx
                        && parsed.frame_type == FrameType::Key
                    {
                        refs.refresh_all_from(map_idx);
                    }
                } else if let Some(slot_state) = &parsed.next_slot_state {
                    refs.refresh(parsed.refresh_frame_flags, slot_state);
                }
            },
            ObuType::RedundantFrameHeader => {
                if let Some(prev_payload) = &last_rewritten_frame_header {
                    write_obu(obu.header, prev_payload, out_tu);
                } else {
                    out_tu.extend_from_slice(obu.raw);
                }
            },
            _ => {
                out_tu.extend_from_slice(obu.raw);
            },
        }
    }

    Ok(())
}

fn resolve_span_seq_injection<'a>(
    tu_idx: usize,
    span: &GopSpan<'a>,
    obus: &[ObuSlice<'_>],
    refs: &mut RefSlots,
) -> Option<&'a [u8]> {
    if tu_idx != span.start_tu {
        return None;
    }

    // Reset reference slots at each closed-GOP span boundary.
    *refs = RefSlots::new();
    let has_seq = obus
        .iter()
        .any(|obu| obu.header.obu_type == ObuType::SequenceHeader);
    if has_seq || span.patched_seq_obu.is_empty() {
        return None;
    }

    Some(span.patched_seq_obu)
}
