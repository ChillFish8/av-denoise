use crate::bitstream::{BitReader, write_leb128};
use crate::error::Av1FgsError;

/// AV1 Open Bitstream Unit (OBU) type codes (AV1 §6.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ObuType {
    SequenceHeader,
    TemporalDelimiter,
    FrameHeader,
    TileGroup,
    Metadata,
    Frame,
    RedundantFrameHeader,
    TileList,
    Padding,
    Reserved(u8),
}

impl ObuType {
    pub(crate) fn from_code(code: u8) -> Self {
        match code {
            1 => Self::SequenceHeader,
            2 => Self::TemporalDelimiter,
            3 => Self::FrameHeader,
            4 => Self::TileGroup,
            5 => Self::Metadata,
            6 => Self::Frame,
            7 => Self::RedundantFrameHeader,
            8 => Self::TileList,
            15 => Self::Padding,
            other => Self::Reserved(other),
        }
    }

    pub(crate) fn to_code(self) -> u8 {
        match self {
            Self::SequenceHeader => 1,
            Self::TemporalDelimiter => 2,
            Self::FrameHeader => 3,
            Self::TileGroup => 4,
            Self::Metadata => 5,
            Self::Frame => 6,
            Self::RedundantFrameHeader => 7,
            Self::TileList => 8,
            Self::Padding => 15,
            Self::Reserved(code) => code & 0x0F,
        }
    }
}

/// Parsed AV1 OBU header (1 byte, plus optional 1-byte extension header).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ObuHeader {
    pub(crate) obu_type: ObuType,
    pub(crate) has_extension: bool,
    pub(crate) has_size_field: bool,
    pub(crate) temporal_id: u8,
    pub(crate) spatial_id: u8,
}

/// Zero-copy slice of a single OBU within an AV1 Temporal Unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ObuSlice<'a> {
    pub(crate) header: ObuHeader,
    pub(crate) raw: &'a [u8],
    pub(crate) payload: &'a [u8],
}

/// Parses all OBUs in a single Temporal Unit byte slice.
pub(crate) fn parse_tu_obus(tu: &[u8]) -> Result<Vec<ObuSlice<'_>>, Av1FgsError> {
    let mut obus = Vec::new();
    let mut pos = 0usize;

    while pos < tu.len() {
        let start = pos;
        let hdr_byte = tu[pos];
        pos += 1;

        if (hdr_byte & 0x80) != 0 {
            return Err(Av1FgsError::InvalidObu("obu_forbidden_bit is set".into()));
        }
        let obu_type = ObuType::from_code((hdr_byte >> 3) & 0x0F);
        let has_extension = (hdr_byte & 0x04) != 0;
        let has_size_field = (hdr_byte & 0x02) != 0;

        let (temporal_id, spatial_id) = read_obu_extension(tu, &mut pos, has_extension)?;

        let payload_len = if has_size_field {
            let mut reader = BitReader::new(&tu[pos..]);
            let size = reader.read_leb128()? as usize;
            let consumed = reader.bit_pos() >> 3;
            pos += consumed;
            size
        } else {
            tu.len() - pos
        };

        let end = pos
            .checked_add(payload_len)
            .ok_or_else(|| Av1FgsError::InvalidObu("obu payload length overflow".into()))?;
        if end > tu.len() {
            return Err(Av1FgsError::UnexpectedEof);
        }

        let header = ObuHeader {
            obu_type,
            has_extension,
            has_size_field,
            temporal_id,
            spatial_id,
        };
        obus.push(ObuSlice {
            header,
            raw: &tu[start..end],
            payload: &tu[pos..end],
        });
        pos = end;
    }

    Ok(obus)
}

/// Appends an OBU with `obu_has_size_field = 1` and minimal-length LEB128 size to `out`.
pub(crate) fn write_obu(header: ObuHeader, payload: &[u8], out: &mut Vec<u8>) {
    let mut hdr_byte = (header.obu_type.to_code() & 0x0F) << 3;
    if header.has_extension {
        hdr_byte |= 0x04;
    }
    // Rewritten OBUs always carry an explicit LEB128 size field.
    hdr_byte |= 0x02;
    out.push(hdr_byte);

    if header.has_extension {
        let ext = ((header.temporal_id & 0x07) << 5) | ((header.spatial_id & 0x03) << 3);
        out.push(ext);
    }

    let size = u32::try_from(payload.len()).expect("OBU payload size exceeds u32::MAX");
    write_leb128(size, out);
    out.extend_from_slice(payload);
}

fn read_obu_extension(tu: &[u8], pos: &mut usize, has_extension: bool) -> Result<(u8, u8), Av1FgsError> {
    if !has_extension {
        return Ok((0, 0));
    }

    if *pos >= tu.len() {
        return Err(Av1FgsError::UnexpectedEof);
    }

    let ext = tu[*pos];
    *pos += 1;
    let temporal_id = (ext >> 5) & 0x07;
    let spatial_id = (ext >> 3) & 0x03;
    if spatial_id > 0 {
        return Err(Av1FgsError::UnsupportedScalableStream { spatial_id });
    }

    Ok((temporal_id, spatial_id))
}
