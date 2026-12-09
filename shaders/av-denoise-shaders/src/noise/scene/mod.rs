pub mod colour;
pub mod predict;

/// The cell reading field holding the mean luma.
const LUMA: u32 = 6;

/// The cell reading field holding the mean Cb, in 8-bit codes.
const CB: u32 = 9;

/// The cell reading field holding the mean Cr, in 8-bit codes.
const CR: u32 = 10;

/// The fields of one cell reading.
const FIELDS: u32 = 12;
