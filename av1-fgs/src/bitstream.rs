use crate::error::Av1FgsError;

/// MSB-first bit reader over a byte slice, implementing AV1 §4.10 & §5.9.25 syntax primitives.
#[derive(Debug, Clone)]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    pub(crate) fn new_at(data: &'a [u8], bit_pos: usize) -> Self {
        Self {
            data,
            bit_pos: bit_pos.min(data.len().saturating_mul(8)),
        }
    }

    pub(crate) fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    pub(crate) fn remaining_bits(&self) -> usize {
        self.data.len().saturating_mul(8).saturating_sub(self.bit_pos)
    }

    pub(crate) fn read_bit(&mut self) -> Result<u8, Av1FgsError> {
        let byte_idx = self.bit_pos >> 3;
        if byte_idx >= self.data.len() {
            return Err(Av1FgsError::UnexpectedEof);
        }
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok((self.data[byte_idx] >> shift) & 1)
    }

    pub(crate) fn read_bool(&mut self) -> Result<bool, Av1FgsError> {
        Ok(self.read_bit()? != 0)
    }

    pub(crate) fn read_bits(&mut self, n: u8) -> Result<u32, Av1FgsError> {
        debug_assert!(n <= 32, "read_bits width {n} exceeds 32");
        if n == 0 {
            return Ok(0);
        }
        let val = self.read_u64(n)?;
        Ok(val as u32)
    }

    pub(crate) fn read_u64(&mut self, n: u8) -> Result<u64, Av1FgsError> {
        debug_assert!(n <= 64, "read_u64 width {n} exceeds 64");
        let n_usize = usize::from(n);
        if self.remaining_bits() < n_usize {
            return Err(Av1FgsError::UnexpectedEof);
        }
        let mut out = 0u64;
        let mut left = n_usize;
        while left > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_in_byte = self.bit_pos & 7;
            let avail = 8 - bit_in_byte;
            let take = left.min(avail);
            let mask = (1u16 << take) - 1;
            let chunk = u64::from((self.data[byte_idx] >> (avail - take)) & (mask as u8));
            out = (out << take) | chunk;
            self.bit_pos += take;
            left -= take;
        }

        Ok(out)
    }

    /// Reads an AV1 §4.10.5 `leb128()` unsigned integer (`<= 8` bytes, value `< 2^32`).
    pub(crate) fn read_leb128(&mut self) -> Result<u32, Av1FgsError> {
        let mut value = 0u64;
        for i in 0..8u32 {
            let byte = self.read_bits(8)?;
            value |= u64::from(byte & 0x7F) << (i * 7);
            if (byte & 0x80) == 0 {
                return u32::try_from(value).map_err(|_| {
                    Av1FgsError::InvalidBitstream(format!("leb128 value {value} exceeds u32::MAX"))
                });
            }
        }

        Err(Av1FgsError::InvalidBitstream(
            "leb128 exceeded maximum length of 8 bytes".into(),
        ))
    }

    /// Reads an AV1 §4.10.3 `uvlc()` variable-length unsigned integer.
    pub(crate) fn read_uvlc(&mut self) -> Result<u32, Av1FgsError> {
        let mut leading_zeros = 0u32;
        loop {
            if self.read_bool()? {
                break;
            }
            leading_zeros += 1;
            if leading_zeros >= 32 {
                // AV1 §4.10.3 specifies returning (1 << 32) - 1 when leadingZeros >= 32.
                return Ok(u32::MAX);
            }
        }
        let value = self.read_bits(leading_zeros as u8)?;
        Ok(value + (1u32 << leading_zeros) - 1)
    }

    /// Reads an AV1 §4.10.3 `ns(n)` non-symmetric unsigned integer in `0..n`.
    pub(crate) fn read_ns(&mut self, n: u32) -> Result<u32, Av1FgsError> {
        if n == 0 {
            return Err(Av1FgsError::InvalidBitstream("ns(0) is undefined".into()));
        }

        if n == 1 {
            return Ok(0);
        }
        let width = 32 - n.leading_zeros();
        let threshold = (1u64 << width) - u64::from(n);
        let value = u64::from(self.read_bits((width - 1) as u8)?);
        if value < threshold {
            return Ok(value as u32);
        }
        let extra = u64::from(self.read_bit()?);
        Ok(((value << 1) - threshold + extra) as u32)
    }

    /// Reads an AV1 §4.10.6 `su(n)` signed `n`-bit two's-complement integer.
    pub(crate) fn read_su(&mut self, n: u8) -> Result<i32, Av1FgsError> {
        if n == 0 || n > 32 {
            return Err(Av1FgsError::InvalidBitstream(format!(
                "invalid su({n}) bit width"
            )));
        }
        let raw = self.read_bits(n)?;
        if n == 32 {
            return Ok(raw as i32);
        }
        let sign_mask = 1u32 << (n - 1);
        if (raw & sign_mask) != 0 {
            Ok((raw as i32) - ((sign_mask << 1) as i32))
        } else {
            Ok(raw as i32)
        }
    }

    /// Reads an AV1 §5.9.25 `decode_subexp(numSyms)` unsigned integer (with `k = 3`).
    pub(crate) fn read_subexp(&mut self, num_syms: u32) -> Result<u32, Av1FgsError> {
        let mut i = 0u32;
        let mut mk = 0u32;
        let base_k = 3u32;
        loop {
            let b2 = if i > 0 { base_k + i - 1 } else { base_k };
            let step = 1u32 << b2;
            if num_syms <= mk.saturating_add(3u32.saturating_mul(step)) {
                let rem = num_syms
                    .checked_sub(mk)
                    .ok_or_else(|| Av1FgsError::InvalidBitstream("subexp underflow".into()))?;
                return Ok(self.read_ns(rem)? + mk);
            }

            if self.read_bool()? {
                i += 1;
                mk += step;
            } else {
                return Ok(self.read_bits(b2 as u8)? + mk);
            }
        }
    }

    /// Reads an AV1 §5.9.25 `decode_signed_subexp_with_ref(low, high, r)`.
    pub(crate) fn read_signed_subexp_with_ref(
        &mut self,
        low: i32,
        high: i32,
        r: i32,
    ) -> Result<i32, Av1FgsError> {
        let mx = high - low;
        if mx <= 0 {
            return Err(Av1FgsError::InvalidBitstream(format!(
                "invalid signed subexp range [{low}, {high})"
            )));
        }
        let offset = self.read_unsigned_subexp_with_ref(mx, r - low)?;
        Ok(offset + low)
    }

    fn read_unsigned_subexp_with_ref(&mut self, mx: i32, r: i32) -> Result<i32, Av1FgsError> {
        let symbol = self.read_subexp(mx as u32)? as i32;
        if (r << 1) <= mx {
            Ok(inverse_recenter(r, symbol))
        } else {
            Ok(mx - 1 - inverse_recenter(mx - 1 - r, symbol))
        }
    }
}

fn inverse_recenter(r: i32, v: i32) -> i32 {
    if v > 2 * r {
        v
    } else if (v & 1) != 0 {
        r + ((v + 1) >> 1)
    } else {
        r - (v >> 1)
    }
}

/// MSB-first bit writer for constructing AV1 syntax elements and rewritten OBU payloads.
#[derive(Debug, Default, Clone)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    bit_len: usize,
}

impl BitWriter {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn with_capacity_bytes(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            bit_len: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn bit_len(&self) -> usize {
        self.bit_len
    }

    pub(crate) fn write_bit(&mut self, bit: u8) {
        let bit_in_byte = self.bit_len & 7;
        if bit_in_byte == 0 {
            self.bytes.push(0);
        }

        if (bit & 1) != 0 {
            let last = self.bytes.len() - 1;
            self.bytes[last] |= 1u8 << (7 - bit_in_byte);
        }
        self.bit_len += 1;
    }

    pub(crate) fn write_bool(&mut self, val: bool) {
        self.write_bit(u8::from(val));
    }

    pub(crate) fn write_bits(&mut self, val: u32, n: u8) {
        debug_assert!(n <= 32, "write_bits width {n} exceeds 32");
        let mut left = usize::from(n);
        while left > 0 {
            let bit_in_byte = self.bit_len & 7;
            if bit_in_byte == 0 {
                self.bytes.push(0);
            }
            let avail = 8 - bit_in_byte;
            let take = left.min(avail);
            let shift_src = left - take;
            let mask = (1u64 << take) - 1;
            let chunk = ((u64::from(val) >> shift_src) & mask) as u8;
            let last = self.bytes.len() - 1;
            self.bytes[last] |= chunk << (avail - take);
            self.bit_len += take;
            left -= take;
        }
    }

    /// Copies bits `start_bit..end_bit` verbatim from `src` into this writer.
    pub(crate) fn copy_bit_range(&mut self, src: &[u8], start_bit: usize, end_bit: usize) {
        debug_assert!(start_bit <= end_bit);
        debug_assert!(end_bit <= src.len() * 8);

        // Fast path: both source and destination are byte-aligned.
        if (start_bit & 7) == 0 && (self.bit_len & 7) == 0 {
            let full_bytes = (end_bit - start_bit) >> 3;
            let start_byte = start_bit >> 3;
            self.bytes
                .extend_from_slice(&src[start_byte..start_byte + full_bytes]);
            self.bit_len += full_bytes * 8;
            let rem_start = start_bit + full_bytes * 8;
            for pos in rem_start..end_bit {
                let bit = (src[pos >> 3] >> (7 - (pos & 7))) & 1;
                self.write_bit(bit);
            }

            return;
        }

        let mut pos = start_bit;
        while pos < end_bit {
            let bit_in_byte = pos & 7;
            let take = (end_bit - pos).min(8 - bit_in_byte);
            let mask = (1u16 << take) - 1;
            let chunk = u32::from((src[pos >> 3] >> (8 - bit_in_byte - take)) & (mask as u8));
            self.write_bits(chunk, take as u8);
            pos += take;
        }
    }

    /// Writes AV1 §5.3.4 `trailing_bits()`: a single `1` bit followed by `0` bits to the next byte boundary.
    pub(crate) fn write_trailing_bits(&mut self) {
        self.write_bit(1);
        self.write_byte_alignment();
    }

    /// Writes AV1 §5.3.5 `byte_alignment()`: `0` bits to the next byte boundary (none if aligned).
    pub(crate) fn write_byte_alignment(&mut self) {
        let rem = self.bit_len & 7;
        if rem != 0 {
            self.write_bits(0, (8 - rem) as u8);
        }
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// Encodes `value` as a minimal-length AV1 LEB128 unsigned integer and appends it to `out`.
pub(crate) fn write_leb128(mut value: u32, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}
