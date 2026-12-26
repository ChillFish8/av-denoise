use std::io::Cursor;

use crate::error::Av1FgsError;
use crate::ivf::{IvfHeader, IvfReader, IvfWriter};

fn valid_header_bytes() -> [u8; 32] {
    let mut header = [0u8; 32];
    header[0..4].copy_from_slice(b"DKIF");
    header[4..6].copy_from_slice(&0u16.to_le_bytes());
    header[6..8].copy_from_slice(&32u16.to_le_bytes());
    header[8..12].copy_from_slice(b"AV01");
    header[12..14].copy_from_slice(&1920u16.to_le_bytes());
    header[14..16].copy_from_slice(&1080u16.to_le_bytes());
    header[16..20].copy_from_slice(&24000u32.to_le_bytes());
    header[20..24].copy_from_slice(&1001u32.to_le_bytes());
    header[24..28].copy_from_slice(&1u32.to_le_bytes());
    header[28..32].copy_from_slice(&0u32.to_le_bytes());
    header
}

#[test]
fn ivf_reader_rejects_bad_magic_version_header_size_fourcc_and_truncated_packet() {
    // Bad magic
    let mut bad_magic = valid_header_bytes();
    bad_magic[0..4].copy_from_slice(b"NOPE");
    assert!(matches!(
        IvfReader::new(Cursor::new(bad_magic)),
        Err(Av1FgsError::InvalidIvf(_))
    ));

    // Bad version
    let mut bad_ver = valid_header_bytes();
    bad_ver[4..6].copy_from_slice(&1u16.to_le_bytes());
    assert!(matches!(
        IvfReader::new(Cursor::new(bad_ver)),
        Err(Av1FgsError::InvalidIvf(_))
    ));

    // Bad header size
    let mut bad_size = valid_header_bytes();
    bad_size[6..8].copy_from_slice(&64u16.to_le_bytes());
    assert!(matches!(
        IvfReader::new(Cursor::new(bad_size)),
        Err(Av1FgsError::InvalidIvf(_))
    ));

    // Bad FourCC
    let mut bad_fourcc = valid_header_bytes();
    bad_fourcc[8..12].copy_from_slice(b"VP90");
    assert!(matches!(
        IvfReader::new(Cursor::new(bad_fourcc)),
        Err(Av1FgsError::InvalidIvf(_))
    ));

    // Truncated header
    assert!(matches!(
        IvfReader::new(Cursor::new(&valid_header_bytes()[..16])),
        Err(Av1FgsError::UnexpectedEof)
    ));

    // Truncated packet payload
    let mut truncated = valid_header_bytes().to_vec();
    truncated.extend_from_slice(&10u32.to_le_bytes()); // claims 10 bytes
    truncated.extend_from_slice(&0u64.to_le_bytes());
    truncated.extend_from_slice(&[1, 2, 3, 4]); // only 4 bytes
    let mut reader = IvfReader::new(Cursor::new(truncated)).expect("header is valid");
    assert!(matches!(reader.next_packet(), Err(Av1FgsError::UnexpectedEof)));
}

#[test]
fn ivf_writer_roundtrip_patches_frame_count_after_bufwriter_flush() {
    let header = IvfHeader {
        width: 1280,
        height: 720,
        timebase_den: 24000,
        timebase_num: 1001,
        frame_count: 0,
        reserved: 0x1234_5678,
    };

    let packets = [
        (0u64, vec![0x12, 0x00, 0x0A, 0x01]),
        (1u64, vec![0x32, 0x02, 0xAA, 0xBB]),
        (5u64, vec![0x12, 0x00]),
    ];

    let mut writer = IvfWriter::new(Cursor::new(Vec::new()), header).expect("IvfWriter::new");
    for (pts, payload) in &packets {
        writer.write_packet(*pts, payload).expect("write_packet");
    }
    let (cursor, written) = writer.finish().expect("finish");
    assert_eq!(written, 3, "written packet count mismatch");

    let raw = cursor.into_inner();
    let mut reader = IvfReader::new(Cursor::new(raw)).expect("IvfReader::new");
    let read_hdr = reader.header();
    assert_eq!(read_hdr.width, 1280);
    assert_eq!(read_hdr.height, 720);
    assert_eq!(read_hdr.timebase_den, 24000);
    assert_eq!(read_hdr.timebase_num, 1001);
    assert_eq!(read_hdr.frame_count, 3, "frame_count must be patched on finish");
    assert_eq!(read_hdr.reserved, 0x1234_5678);

    for (expected_pts, expected_payload) in &packets {
        let pkt = reader
            .next_packet()
            .expect("next_packet")
            .expect("expected packet");
        assert_eq!(pkt.pts, *expected_pts);
        assert_eq!(pkt.payload, *expected_payload);
    }
    assert!(reader.next_packet().expect("eof").is_none(), "expected EOF");
}
