use std::io::{BufReader, BufWriter, ErrorKind, Read, Seek, SeekFrom, Write};

use crate::error::Av1FgsError;

const IVF_MAGIC: &[u8; 4] = b"DKIF";
const IVF_FOURCC_AV01: &[u8; 4] = b"AV01";
const IVF_HEADER_SIZE: u16 = 32;
const IVF_FRAME_COUNT_OFFSET: u64 = 24;

/// Parsed 32-byte IVF container header for an AV1 elementary stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IvfHeader {
    /// Coded frame width stored in the IVF header.
    pub width: u16,
    /// Coded frame height stored in the IVF header.
    pub height: u16,
    /// Timebase denominator (rate, bytes `16..20`).
    pub timebase_den: u32,
    /// Timebase numerator (scale, bytes `20..24`).
    pub timebase_num: u32,
    /// Number of packets recorded in the IVF header (bytes `24..28`).
    pub frame_count: u32,
    /// Reserved trailing 32-bit field (bytes `28..32`).
    pub reserved: u32,
}

impl IvfHeader {
    fn from_bytes(buf: &[u8; 32]) -> Result<Self, Av1FgsError> {
        if &buf[0..4] != IVF_MAGIC {
            return Err(Av1FgsError::InvalidIvf(format!(
                "bad magic {:?}, expected DKIF",
                &buf[0..4]
            )));
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version != 0 {
            return Err(Av1FgsError::InvalidIvf(format!(
                "unsupported ivf version {version}, expected 0"
            )));
        }
        let header_size = u16::from_le_bytes([buf[6], buf[7]]);
        if header_size != IVF_HEADER_SIZE {
            return Err(Av1FgsError::InvalidIvf(format!(
                "unsupported ivf header size {header_size}, expected {IVF_HEADER_SIZE}"
            )));
        }

        if &buf[8..12] != IVF_FOURCC_AV01 {
            return Err(Av1FgsError::InvalidIvf(format!(
                "unsupported fourcc {:?}, expected AV01",
                &buf[8..12]
            )));
        }
        Ok(Self {
            width: u16::from_le_bytes([buf[12], buf[13]]),
            height: u16::from_le_bytes([buf[14], buf[15]]),
            timebase_den: u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
            timebase_num: u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]),
            frame_count: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            reserved: u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
        })
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut buf = [0u8; 32];
        buf[0..4].copy_from_slice(IVF_MAGIC);
        buf[4..6].copy_from_slice(&0u16.to_le_bytes());
        buf[6..8].copy_from_slice(&IVF_HEADER_SIZE.to_le_bytes());
        buf[8..12].copy_from_slice(IVF_FOURCC_AV01);
        buf[12..14].copy_from_slice(&self.width.to_le_bytes());
        buf[14..16].copy_from_slice(&self.height.to_le_bytes());
        buf[16..20].copy_from_slice(&self.timebase_den.to_le_bytes());
        buf[20..24].copy_from_slice(&self.timebase_num.to_le_bytes());
        buf[24..28].copy_from_slice(&self.frame_count.to_le_bytes());
        buf[28..32].copy_from_slice(&self.reserved.to_le_bytes());
        buf
    }
}

/// One IVF packet representing a single AV1 Temporal Unit.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IvfPacket {
    pub(crate) pts: u64,
    pub(crate) payload: Vec<u8>,
}

/// Streaming IVF reader for AV1 streams.
pub(crate) struct IvfReader<R> {
    inner: BufReader<R>,
    header: IvfHeader,
    pos: u64,
}

impl<R: Read> IvfReader<R> {
    pub(crate) fn new(reader: R) -> Result<Self, Av1FgsError> {
        let mut inner = BufReader::new(reader);
        let mut buf = [0u8; 32];
        read_exact_or_eof(&mut inner, &mut buf)?;
        let header = IvfHeader::from_bytes(&buf)?;
        Ok(Self {
            inner,
            header,
            pos: u64::from(IVF_HEADER_SIZE),
        })
    }

    pub(crate) fn header(&self) -> &IvfHeader {
        &self.header
    }

    /// Reads the next IVF packet payload into `payload` (reusing its allocation), returning
    /// `Some((packet_byte_offset, pts))` or `None` at clean EOF.
    pub(crate) fn next_packet_into(
        &mut self,
        payload: &mut Vec<u8>,
    ) -> Result<Option<(u64, u64)>, Av1FgsError> {
        let packet_offset = self.pos;
        let mut pkt_hdr = [0u8; 12];
        let mut read_so_far = 0usize;
        while read_so_far < pkt_hdr.len() {
            match self.inner.read(&mut pkt_hdr[read_so_far..]) {
                Ok(0) => {
                    if read_so_far == 0 {
                        return Ok(None);
                    }

                    return Err(Av1FgsError::UnexpectedEof);
                },
                Ok(n) => read_so_far += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(Av1FgsError::Io(e)),
            }
        }
        let payload_size = u32::from_le_bytes([pkt_hdr[0], pkt_hdr[1], pkt_hdr[2], pkt_hdr[3]]) as usize;
        let pts = u64::from_le_bytes([
            pkt_hdr[4],
            pkt_hdr[5],
            pkt_hdr[6],
            pkt_hdr[7],
            pkt_hdr[8],
            pkt_hdr[9],
            pkt_hdr[10],
            pkt_hdr[11],
        ]);
        payload.resize(payload_size, 0);
        read_exact_or_eof(&mut self.inner, payload)?;
        let packet_bytes = 12u64
            .checked_add(payload_size as u64)
            .ok_or_else(|| Av1FgsError::InvalidIvf("ivf packet length overflow".into()))?;
        self.pos = self
            .pos
            .checked_add(packet_bytes)
            .ok_or_else(|| Av1FgsError::InvalidIvf("ivf byte offset overflow".into()))?;
        Ok(Some((packet_offset, pts)))
    }

    #[cfg(test)]
    pub(crate) fn next_packet(&mut self) -> Result<Option<IvfPacket>, Av1FgsError> {
        let mut payload = Vec::new();
        let Some((_, pts)) = self.next_packet_into(&mut payload)? else {
            return Ok(None);
        };
        Ok(Some(IvfPacket { pts, payload }))
    }
}

impl<R: Read + Seek> IvfReader<R> {
    pub(crate) fn seek_to_packet(&mut self, byte_offset: u64) -> Result<(), Av1FgsError> {
        self.inner.seek(SeekFrom::Start(byte_offset))?;
        self.pos = byte_offset;
        Ok(())
    }
}

/// Streaming IVF writer that buffers writes and patches `frame_count` on [IvfWriter::finish].
pub(crate) struct IvfWriter<W: Write + Seek> {
    inner: BufWriter<W>,
    written_packets: u32,
}

impl<W: Write + Seek> IvfWriter<W> {
    pub(crate) fn new(writer: W, header: IvfHeader) -> Result<Self, Av1FgsError> {
        let mut inner = BufWriter::new(writer);
        inner.write_all(&header.to_bytes())?;
        Ok(Self {
            inner,
            written_packets: 0,
        })
    }

    pub(crate) fn write_packet(&mut self, pts: u64, payload: &[u8]) -> Result<(), Av1FgsError> {
        let payload_len = u32::try_from(payload.len()).map_err(|_| {
            Av1FgsError::InvalidIvf(format!("packet payload size {} exceeds u32::MAX", payload.len()))
        })?;
        self.inner.write_all(&payload_len.to_le_bytes())?;
        self.inner.write_all(&pts.to_le_bytes())?;
        self.inner.write_all(payload)?;
        self.written_packets = self
            .written_packets
            .checked_add(1)
            .ok_or_else(|| Av1FgsError::InvalidIvf("ivf packet count exceeds u32::MAX".into()))?;
        Ok(())
    }

    /// Flushes the internal `BufWriter`, unwraps the underlying writer, and patches `frame_count`.
    pub(crate) fn finish(mut self) -> Result<(W, u32), Av1FgsError> {
        self.inner.flush()?;
        let mut raw = self
            .inner
            .into_inner()
            .map_err(|err| Av1FgsError::Io(err.into_error()))?;
        raw.seek(SeekFrom::Start(IVF_FRAME_COUNT_OFFSET))?;
        raw.write_all(&self.written_packets.to_le_bytes())?;
        raw.flush()?;
        Ok((raw, self.written_packets))
    }
}

fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<(), Av1FgsError> {
    match reader.read_exact(buf) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => Err(Av1FgsError::UnexpectedEof),
        Err(e) => Err(Av1FgsError::Io(e)),
    }
}
