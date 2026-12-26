use crate::bitstream::{BitReader, BitWriter, write_leb128};
use crate::error::Av1FgsError;

#[test]
fn bit_reader_writer_roundtrip_arbitrary_widths() {
    let items: &[(u8, u32)] = &[
        (1, 1),
        (3, 5),
        (7, 0x5A),
        (9, 0x1A3),
        (16, 0xBEEF),
        (32, 0xDEAD_C0DE),
        (1, 0),
        (5, 0x1F),
    ];

    let mut writer = BitWriter::new();
    for &(bits, val) in items {
        writer.write_bits(val, bits);
    }
    let total_bits: usize = items.iter().map(|&(b, _)| usize::from(b)).sum();
    assert_eq!(writer.bit_len(), total_bits, "writer bit_len mismatch");

    let bytes = writer.into_bytes();
    let mut reader = BitReader::new(&bytes);
    for &(bits, expected) in items {
        let actual = reader.read_bits(bits).expect("read_bits should succeed");
        assert_eq!(actual, expected, "roundtrip mismatch for {bits}-bit value");
    }
    assert_eq!(reader.bit_pos(), total_bits, "reader bit_pos mismatch");
}

#[test]
fn leb128_roundtrip_and_overflow_rejection() {
    for &val in &[0u32, 1, 127, 128, 16383, 16384, 0x0FFF_FFFF, u32::MAX] {
        let mut buf = Vec::new();
        write_leb128(val, &mut buf);
        assert!(buf.len() <= 8, "LEB128 encoding must fit in <= 8 bytes");
        let mut reader = BitReader::new(&buf);
        let decoded = reader.read_leb128().expect("read_leb128 should succeed");
        assert_eq!(decoded, val, "LEB128 roundtrip mismatch for {val}");
        assert_eq!(
            reader.bit_pos(),
            buf.len() * 8,
            "LEB128 should consume all written bytes"
        );
    }

    // 9-byte LEB128 (all continuation bits set in first 8 bytes) must be rejected.
    let too_long = [0x80u8; 9];
    let mut reader = BitReader::new(&too_long);
    let err = reader.read_leb128().expect_err("9-byte LEB128 must fail");
    assert!(
        matches!(err, Av1FgsError::InvalidBitstream(_)),
        "expected InvalidBitstream for 9-byte LEB128, got {err:?}"
    );

    // Value >= 2^32 encoded in 5 bytes (5th byte has bit 4 set -> 2^32).
    let overflow = [0x80u8, 0x80, 0x80, 0x80, 0x10];
    let mut reader = BitReader::new(&overflow);
    let err = reader.read_leb128().expect_err("LEB128 >= 2^32 must fail");
    assert!(
        matches!(err, Av1FgsError::InvalidBitstream(_)),
        "expected InvalidBitstream for LEB128 overflow, got {err:?}"
    );
}

#[test]
fn uvlc_ns_su_subexp_match_av1_spec() {
    // AV1 §4.10.3 uvlc: 0 -> 1, 1 -> 010, 2 -> 011, 3 -> 00100, 6 -> 00111
    let mut writer = BitWriter::new();
    writer.write_bits(0b1, 1); // 0
    writer.write_bits(0b010, 3); // 1
    writer.write_bits(0b011, 3); // 2
    writer.write_bits(0b00100, 5); // 3
    writer.write_bits(0b00111, 5); // 6
    let bytes = writer.into_bytes();
    let mut reader = BitReader::new(&bytes);
    for &expected in &[0u32, 1, 2, 3, 6] {
        assert_eq!(
            reader.read_uvlc().expect("uvlc read"),
            expected,
            "uvlc mismatch for {expected}"
        );
    }

    // AV1 §4.10.3 ns(n) with n = 5: w = 3, m = 3.
    // v < 3 -> 2 bits (00 -> 0, 01 -> 1, 10 -> 2); v >= 3 -> 3 bits (110 -> 3, 111 -> 4).
    let mut writer = BitWriter::new();
    writer.write_bits(0b00, 2); // 0
    writer.write_bits(0b01, 2); // 1
    writer.write_bits(0b10, 2); // 2
    writer.write_bits(0b110, 3); // 3
    writer.write_bits(0b111, 3); // 4
    let bytes = writer.into_bytes();
    let mut reader = BitReader::new(&bytes);
    for expected in 0..5u32 {
        assert_eq!(
            reader.read_ns(5).expect("ns(5) read"),
            expected,
            "ns(5) mismatch for {expected}"
        );
    }

    // AV1 §4.10.6 su(n): signed n-bit two's complement.
    let mut writer = BitWriter::new();
    writer.write_bits(0b0_111, 4); // +7
    writer.write_bits(0b1_000, 4); // -8
    writer.write_bits(0b1_111, 4); // -1
    let bytes = writer.into_bytes();
    let mut reader = BitReader::new(&bytes);
    assert_eq!(reader.read_su(4).expect("su(4) +7"), 7);
    assert_eq!(reader.read_su(4).expect("su(4) -8"), -8);
    assert_eq!(reader.read_su(4).expect("su(4) -1"), -1);

    // AV1 §5.9.25 decode_signed_subexp_with_ref:
    // low = -10, high = 10, k = 3, r = 0 -> num_syms = 20.
    // subexp(20, 3): 0-bit followed by 3 bits (0..8) -> v = 0 -> inverse_recenter(10, 0) = 10 -> +low = 0.
    // v = 1 -> inverse_recenter(10, 1) = 11 -> +low = 1; v = 2 -> 9 -> -1.
    let mut writer = BitWriter::new();
    writer.write_bits(0b0_000, 4); // subexp = 0 -> ref + 0 = 0
    writer.write_bits(0b0_001, 4); // subexp = 1 -> ref + 1 = 1
    writer.write_bits(0b0_010, 4); // subexp = 2 -> ref - 1 = -1
    let bytes = writer.into_bytes();
    let mut reader = BitReader::new(&bytes);
    assert_eq!(
        reader
            .read_signed_subexp_with_ref(-10, 10, 0)
            .expect("signed_subexp 0"),
        0
    );
    assert_eq!(
        reader
            .read_signed_subexp_with_ref(-10, 10, 0)
            .expect("signed_subexp +1"),
        1
    );
    assert_eq!(
        reader
            .read_signed_subexp_with_ref(-10, 10, 0)
            .expect("signed_subexp -1"),
        -1
    );
}

#[test]
fn trailing_bits_always_appends_one_bit_even_when_byte_aligned() {
    let mut aligned = BitWriter::new();
    aligned.write_bits(0xAB, 8);
    aligned.write_trailing_bits();
    assert_eq!(
        aligned.into_bytes(),
        vec![0xAB, 0x80],
        "byte-aligned trailing_bits must emit a full 0x80 byte"
    );

    let mut unaligned = BitWriter::new();
    unaligned.write_bits(0b101_0101, 7);
    unaligned.write_trailing_bits();
    assert_eq!(
        unaligned.into_bytes(),
        vec![0b1010_1011],
        "7-bit trailing_bits must emit a single trailing 1 bit in the same byte"
    );
}

#[test]
fn byte_alignment_emits_zero_bits_when_already_aligned() {
    let mut aligned = BitWriter::new();
    aligned.write_bits(0xAB, 8);
    aligned.write_byte_alignment();
    assert_eq!(
        aligned.into_bytes(),
        vec![0xAB],
        "byte-aligned byte_alignment must emit 0 bits"
    );

    let mut unaligned = BitWriter::new();
    unaligned.write_bits(0b1_0101, 5);
    unaligned.write_byte_alignment();
    assert_eq!(
        unaligned.into_bytes(),
        vec![0b1010_1000],
        "5-bit byte_alignment must pad 3 zero bits"
    );
}

#[test]
fn copy_bit_range_copies_verbatim_across_unaligned_offsets() {
    let src = [0b1101_0110u8, 0b0011_1100, 0b1010_0101, 0b1111_0000];
    let mut writer = BitWriter::new();
    writer.write_bits(0b1_0011, 5);
    writer.copy_bit_range(&src, 3, 29);
    assert_eq!(
        writer.bit_len(),
        5 + 26,
        "bit_len should reflect prefix + copied range"
    );

    let out = writer.into_bytes();
    let mut r_out = BitReader::new(&out);
    assert_eq!(r_out.read_bits(5).expect("prefix"), 0b1_0011);

    let mut r_src = BitReader::new(&src);
    let _ = r_src.read_bits(3).expect("skip 3");
    for i in 0..26 {
        assert_eq!(
            r_out.read_bit().expect("out bit"),
            r_src.read_bit().expect("src bit"),
            "bit mismatch at copied offset {i}"
        );
    }
}
