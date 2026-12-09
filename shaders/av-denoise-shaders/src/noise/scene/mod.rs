pub mod cells;
pub mod colour;
pub mod predict;

/// The cell reading field holding the grain level.
const LEVEL: u32 = 0;

/// The cell reading field holding the mean squared gradient.
const GRADIENT: u32 = 1;

/// The cell reading field holding the mean squared high-pass.
const DETAIL: u32 = 2;

/// The cell reading field holding the median member speed.
const MOTION: u32 = 3;

/// The cell reading field holding the lag 1 energy.
const LAG1: u32 = 4;

/// The cell reading field holding the lag 2 energy.
const LAG2: u32 = 5;

/// The cell reading field holding the mean luma.
const LUMA: u32 = 6;

/// The cell reading field holding the lowest luma.
const LUMA_MIN: u32 = 7;

/// The cell reading field holding the highest luma.
const LUMA_MAX: u32 = 8;

/// The cell reading field holding the mean Cb, in 8-bit codes.
const CB: u32 = 9;

/// The cell reading field holding the mean Cr, in 8-bit codes.
const CR: u32 = 10;

/// The cell reading field holding the independent members of the stack.
const LOOKS: u32 = 11;

/// The fields of one cell reading.
const FIELDS: u32 = 12;
