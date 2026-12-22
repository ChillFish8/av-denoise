use crate::error::Av1FgsError;
use crate::obu::{ObuHeader, ObuType, parse_tu_obus, write_obu};

#[test]
fn parse_tu_obus_handles_sized_unsized_and_temporal_extension() {
    let mut tu = Vec::new();
    // 1. OBU_TEMPORAL_DELIMITER (type 2), has_size_field = 1, size = 0
    tu.push((2u8 << 3) | 0x02);
    tu.push(0x00);

    // 2. OBU_SEQUENCE_HEADER (type 1), has_extension = 1, has_size_field = 1,
    //    temporal_id = 2, spatial_id = 0, payload = [0xAA, 0xBB, 0xCC]
    tu.push((1u8 << 3) | 0x04 | 0x02);
    tu.push(2u8 << 5);
    tu.push(3);
    tu.extend_from_slice(&[0xAA, 0xBB, 0xCC]);

    // 3. Trailing OBU_FRAME (type 6), has_size_field = 0, payload = [0x11, 0x22]
    tu.push(6u8 << 3);
    tu.extend_from_slice(&[0x11, 0x22]);

    let obus = parse_tu_obus(&tu).expect("parse_tu_obus should succeed");
    assert_eq!(obus.len(), 3, "expected 3 OBUs");

    assert_eq!(obus[0].header.obu_type, ObuType::TemporalDelimiter);
    assert!(obus[0].header.has_size_field);
    assert!(obus[0].payload.is_empty());

    assert_eq!(obus[1].header.obu_type, ObuType::SequenceHeader);
    assert!(obus[1].header.has_extension);
    assert_eq!(obus[1].header.temporal_id, 2);
    assert_eq!(obus[1].header.spatial_id, 0);
    assert_eq!(obus[1].payload, &[0xAA, 0xBB, 0xCC]);

    assert_eq!(obus[2].header.obu_type, ObuType::Frame);
    assert!(!obus[2].header.has_size_field);
    assert_eq!(obus[2].payload, &[0x11, 0x22]);
}

#[test]
fn parse_tu_obus_rejects_forbidden_bit_and_nonzero_spatial_id() {
    // Forbidden bit (0x80) set
    let bad_forbidden = [0x80 | (2u8 << 3) | 0x02, 0x00];
    assert!(matches!(
        parse_tu_obus(&bad_forbidden),
        Err(Av1FgsError::InvalidObu(_))
    ));

    // Extension header with spatial_id = 1
    let scalable = [(6u8 << 3) | 0x04 | 0x02, 1u8 << 3, 0x00];
    assert!(matches!(
        parse_tu_obus(&scalable),
        Err(Av1FgsError::UnsupportedScalableStream { spatial_id: 1 })
    ));
}

#[test]
fn write_obu_always_emits_size_field_and_roundtrips() {
    let header = ObuHeader {
        obu_type: ObuType::Frame,
        has_extension: true,
        has_size_field: false, // should be forced to true on write
        temporal_id: 3,
        spatial_id: 0,
    };
    let payload = vec![0x5Au8; 130]; // exercises 2-byte LEB128
    let mut out = Vec::new();
    write_obu(header, &payload, &mut out);

    let parsed = parse_tu_obus(&out).expect("roundtrip parse");
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].header.obu_type, ObuType::Frame);
    assert!(
        parsed[0].header.has_size_field,
        "write_obu must set obu_has_size_field"
    );
    assert!(parsed[0].header.has_extension);
    assert_eq!(parsed[0].header.temporal_id, 3);
    assert_eq!(parsed[0].header.spatial_id, 0);
    assert_eq!(parsed[0].payload, payload.as_slice());
}
