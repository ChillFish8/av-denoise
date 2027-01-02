mod cell_shift;
mod cell_stats;
pub mod cells;
pub mod colour;
pub mod eb_map;
pub mod predict;

/// The cell reading field holding the spatial-MAD temporal variance.
const LEVEL: u32 = 0;

/// The cell reading field holding the mean `8x8` DCT mid-band (`u + v` in `2..=5`) energy.
const SPATIAL_MID: u32 = 1;

/// The cell reading field holding the mean `8x8` DCT fine-band (`u + v` in `6..=12`) energy.
const SPATIAL_FINE: u32 = 2;

/// The cell reading field holding the median member speed.
const MOTION: u32 = 3;

/// The cell reading field holding the mean forward-backward confidence across present uncut members.
const CONF_MEAN: u32 = 4;

/// The cell reading field holding the mean luma.
const LUMA: u32 = 5;

/// The cell reading field holding the lowest luma.
const LUMA_MIN: u32 = 6;

/// The cell reading field holding the highest luma.
const LUMA_MAX: u32 = 7;

/// The cell reading field holding the mean Cb, in 8-bit codes.
const CB: u32 = 8;

/// The cell reading field holding the mean Cr, in 8-bit codes.
const CR: u32 = 9;

/// The cell reading field holding the independent members of the stack.
const LOOKS: u32 = 10;

/// The fields of one cell reading.
const FIELDS: u32 = 11;
